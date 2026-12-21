#!/usr/bin/env Rscript
# Stacked post-topic logistic regressions: three engagement types, politician and
# topic fixed effects, politician-clustered inference, election interactions,
# and topic-specific feedback slopes.
# Marginal probability contrasts include the estimated fixed effects.
# Politician-cluster bootstrapping refits all seven model specifications for
# each engagement type to estimate percentile confidence intervals, bootstrap
# standard errors, and E2 tests of election-period differences in AMEs.
#
# Publication run (Linux/Unix for multiple bootstrap workers):
#   Rscript 02_fit_stacked_parallel.R data/stacked_models.csv models_jop --threads=1 --bootstrap-workers=16 --bootstrap-reps=1000
# Diagnostic run (not suitable for publication inference):
#   Rscript 02_fit_stacked_parallel.R data/stacked_models.csv test_jop --threads=1 --bootstrap-workers=2 --feedback=likes --bootstrap-reps=10
# A coefficient/AME diagnostic run without bootstrap uses --bootstrap-reps=0.
# Optional bootstrap reuse: supply --reuse-bootstrap-from=<directory> for
# a complete compatible A2/E2/T1 bootstrap archive and a separate output
# directory. The archive must use identical input data, model specifications,
# sampling sequence, and seed. Validation includes endpoint refits.
#
# Dependencies: data.table, fixest

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) {
  stop("Usage: Rscript 02_fit_stacked_parallel.R <stacked.csv> <output-dir> [--threads=1] [--bootstrap-workers=1] [--feedback=all|likes|comments|shares] [--ame-posts=0] [--bootstrap-reps=0] [--bootstrap-seed=20261123] [--reuse-bootstrap-from=<archive-dir>]", call. = FALSE)
}
input_file <- args[[1L]]
out_dir <- args[[2L]]
option_value <- function(prefix, default) {
  vals <- grep(paste0("^--", prefix, "="), args[-c(1L, 2L)], value = TRUE)
  if (length(vals)) sub(paste0("^--", prefix, "="), "", vals[[1L]]) else default
}
threads <- as.integer(option_value("threads", "1"))
bootstrap_workers <- as.integer(option_value("bootstrap-workers", "1"))
selection <- option_value("feedback", "all")
ame_posts <- as.integer(option_value("ame-posts", "0"))
bootstrap_reps <- as.integer(option_value("bootstrap-reps", "0"))
bootstrap_seed <- as.integer(option_value("bootstrap-seed", "20261123"))
reuse_dir <- option_value("reuse-bootstrap-from", "")
reuse_bootstrap <- nzchar(reuse_dir)
if (reuse_bootstrap && (bootstrap_reps != 1000L || selection != "all" || ame_posts != 0L)) {
  stop("Reuse requires all feedback types, exactly 1000 replications, and full-sample AMEs.")
}
if (!(selection %in% c("all", "likes", "comments", "shares"))) stop("Invalid --feedback")
if (anyNA(c(threads, bootstrap_workers, ame_posts, bootstrap_reps, bootstrap_seed)) ||
    threads < 1L || bootstrap_workers < 1L || ame_posts < 0L || bootstrap_reps < 0L || bootstrap_seed < 0L ||
    (bootstrap_reps == 1L)) {
  stop("Invalid options (bootstrap-reps must be 0 or >=2)")
}
if (bootstrap_reps > 0L && ame_posts > 0L) {
  stop("For bootstrap inference, use full-sample AMEs (--ame-posts=0).")
}
if (bootstrap_reps > 0L && bootstrap_reps < 399L) {
  warning("Fewer than 399 bootstrap draws: use exactly 1000 for final inference; current run is exploratory.")
}
if (bootstrap_workers > 1L && threads != 1L) {
  stop("For parallel bootstrap, specify --threads=1 to avoid nested parallelism.")
}
if (bootstrap_workers > 1L && .Platform$OS.type != "unix") {
  stop("Parallel bootstrap workers use forked processes and require Linux/Unix.")
}
known <- c("--threads=", "--bootstrap-workers=", "--feedback=", "--ame-posts=", "--bootstrap-reps=", "--bootstrap-seed=", "--reuse-bootstrap-from=")
other <- args[-c(1L, 2L)]
if (length(other) && any(!vapply(other, function(x) any(startsWith(x, known)), logical(1)))) {
  stop("Unknown option. Valid: --threads, --bootstrap-workers, --feedback, --ame-posts, --bootstrap-reps, --bootstrap-seed, --reuse-bootstrap-from")
}
feedback_types <- if (selection == "all") c("likes", "comments", "shares") else selection
fixest::setFixest_nthreads(threads)
data.table::setDTthreads(threads)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(out_dir, "stacked_bootstrap_draws.csv"))) {
  stop("Existing bootstrap checkpoint found. Use a new output directory to protect previous results.")
}

message("Reading ", input_file)
d <- data.table::fread(input_file, showProgress = FALSE)
d[, `:=`(politician_id = factor(politician_id), topic_id = factor(topic_id))]
# 0 = outside election; 1 = election. From Script 01's 2011/2015 windows.
d[, election_period := as.integer(election_period)]

# Full-sample standard deviations, shared across all model comparisons.
measure_terms <- c(paste0("feedback_advantage_", feedback_types),
                   "own_topic_share", "other_topic_share")
sd_values <- vapply(measure_terms, function(x) stats::sd(d[[x]]), numeric(1))
sd_out <- data.table(term = names(sd_values), sd = as.numeric(sd_values),
                     n = nrow(d))
fwrite(sd_out, file.path(out_dir, "stacked_standard_deviations.csv"))

# A models use continuous feedback advantage, and B models use an indicator
# of recently engaging issues. Models 1 and 2 exclude/include attention controls.
# E models interact continuous feedback advantage with election_period.
model_specs <- list(
  A1 = list(kind = "advantage", controls = FALSE, election = FALSE),
  A2 = list(kind = "advantage", controls = TRUE,  election = FALSE),
  B1 = list(kind = "indicator", controls = FALSE, election = FALSE),
  B2 = list(kind = "indicator", controls = TRUE,  election = FALSE),
  E1 = list(kind = "advantage", controls = FALSE, election = TRUE),
  E2 = list(kind = "advantage", controls = TRUE,  election = TRUE)
)
formula_for <- function(spec, x) {
  main <- if (spec$election) paste0(x, " * election_period") else x
  if (spec$controls) main <- paste(main, "own_topic_share + other_topic_share", sep = " + ")
  stats::as.formula(paste0("y ~ ", main, " | politician_id + topic_id"))
}

# For continuous predictors, evaluate a +1 full-sample-SD contrast at each
# observation; for binary issue indicators, evaluate the 0-to-1 contrast.
# The predicted probabilities and conditional delta-method gradients use the
# same explicit counterfactuals and include estimated fixed-effect intercepts.
#
# Inference: conditional delta method, with politician-clustered slope VCOV.
# The uncertainty in estimated politician/topic fixed-effect intercepts is NOT
# propagated.  For full uncertainty, use a politician-cluster bootstrap.

# Design matrix for the non-absorbed regression slopes. This script has only
# ordinary numeric predictors and feedback:election_period interactions.
slope_matrix <- function(dat, coef_names) {
  columns <- lapply(coef_names, function(term) {
    if (term %in% names(dat)) return(as.numeric(dat[[term]]))
    parts <- strsplit(term, ":", fixed = TRUE)[[1L]]
    if (length(parts) == 2L && all(parts %in% names(dat))) {
      return(as.numeric(dat[[parts[[1L]]]]) * as.numeric(dat[[parts[[2L]]]]))
    }
    stop("Conditional AME SE: unexpected model term: ", term)
  })
  out <- do.call(cbind, columns)
  colnames(out) <- coef_names
  out
}

# Independent sanity check against direct counterfactual RESPONSE predictions
# from fixest, including the absorbed politician and topic effects.  This
# checks the observed and modified predictions (NOT a second AME package).
verify_counterfactual_predictions <- function(fit, dat, variable, delta) {
  n <- nrow(dat)
  rows <- unique(as.integer(round(seq(1, n, length.out = min(n, 12L)))))
  if ("election_period" %in% names(dat)) {
    rows <- unique(c(rows, head(which(dat$election_period == 0L), 3L),
                     head(which(dat$election_period == 1L), 3L)))
  }
  rows <- rows[rows >= 1L & rows <= n]
  sample_data <- dat[rows, , drop = FALSE]
  low_data <- sample_data
  high_data <- sample_data
  is_binary <- startsWith(variable, "engaging_issue_")
  if (is_binary) {
    low_data[[variable]] <- 0
    high_data[[variable]] <- 1
  } else {
    high_data[[variable]] <- high_data[[variable]] + delta
  }
  predicted_low <- as.numeric(stats::predict(fit, newdata = low_data, type = "response"))
  predicted_high <- as.numeric(stats::predict(fit, newdata = high_data, type = "response"))
  eta <- as.numeric(stats::predict(fit, newdata = sample_data, type = "link"))
  beta <- stats::coef(fit)
  slope <- rep(unname(beta[[variable]]), nrow(sample_data))
  interaction_terms <- intersect(
    c(paste0(variable, ":election_period"), paste0("election_period:", variable)),
    names(beta)
  )
  if (length(interaction_terms) == 1L) {
    slope <- slope + unname(beta[[interaction_terms]]) * as.numeric(sample_data$election_period)
  }
  x <- as.numeric(sample_data[[variable]])
  lo <- if (is_binary) rep(0, length(x)) else x
  hi <- if (is_binary) rep(1, length(x)) else x + delta
  direct_low <- stats::plogis(eta + slope * (lo - x))
  direct_high <- stats::plogis(eta + slope * (hi - x))
  err <- max(abs(c(predicted_low - direct_low, predicted_high - direct_high)))
  if (!is.finite(err) || err > 1e-7) {
    stop(sprintf("Counterfactual prediction check failed for %s: max difference %.8g", variable, err))
  }
}

get_ames <- function(fit, newdata, focal, sd_values, group_by_election = FALSE) {
  beta <- stats::coef(fit)
  V <- stats::vcov(fit, vcov = ~politician_id)
  V <- V[names(beta), names(beta), drop = FALSE]
  eta_observed <- as.numeric(stats::predict(fit, newdata = newdata, type = "link"))
  if (length(eta_observed) != nrow(newdata) || any(!is.finite(eta_observed))) {
    stop("Conditional AME: predictions are not finite for all evaluation rows")
  }
  n_clusters <- data.table::uniqueN(d$politician_id[fixest::obs(fit)])
  critical <- stats::qt(0.975, df = n_clusters - 1L)
  results <- list()

  for (variable in focal) {
    if (!variable %in% names(beta)) stop("Focal slope missing: ", variable)
    is_binary <- startsWith(variable, "engaging_issue_")
    increment <- if (is_binary) 1 else unname(sd_values[[variable]])
    verify_counterfactual_predictions(fit, newdata, variable, increment)
    interaction_terms <- intersect(
      c(paste0(variable, ":election_period"), paste0("election_period:", variable)),
      names(beta)
    )
    if (length(interaction_terms) > 1L) stop("Multiple election interaction slopes")
    interaction_beta <- if (length(interaction_terms)) unname(beta[[interaction_terms]]) else 0
    periods <- if (group_by_election) c(0L, 1L) else NA_integer_

    for (e in periods) {
      # Both election AMEs are evaluated on the SAME full reference population,
      # setting the election indicator counterfactually to 0 or 1.  We do NOT
      # subset to posts observed in each period.
      evaluation <- newdata
      if (group_by_election) {
        if (!"election_period" %in% names(beta)) stop("Election main slope missing")
        evaluation$election_period <- rep.int(e, nrow(evaluation))
        x <- as.numeric(newdata[[variable]])
        eta0 <- eta_observed +
          (e - as.numeric(newdata$election_period)) *
          (unname(beta[["election_period"]]) + interaction_beta * x)
        slope <- unname(beta[[variable]]) + interaction_beta * e
        # Check several FULL counterfactual predictions from fixest explicitly.
        check <- unique(as.integer(round(seq(1L, nrow(newdata), length.out = min(12L, nrow(newdata))))))
        check_data <- evaluation[check, , drop = FALSE]
        check_pred <- as.numeric(stats::predict(fit, newdata = check_data, type = "link"))
        if (max(abs(check_pred - eta0[check])) > 1e-7) {
          stop("Election counterfactual predictions fail direct fixest check")
        }
      } else {
        eta0 <- eta_observed
        slope <- unname(beta[[variable]])
      }
      x <- as.numeric(evaluation[[variable]])
      dx0 <- if (is_binary) -x else rep.int(0, length(x))
      dx1 <- if (is_binary) 1 - x else rep.int(increment, length(x))
      p0 <- stats::plogis(eta0 + slope * dx0)
      p1 <- stats::plogis(eta0 + slope * dx1)
      estimate <- mean(p1 - p0)

      # Conditional delta method holding estimated politician/topic FE fixed.
      X <- slope_matrix(evaluation, names(beta))
      s0 <- p0 * (1 - p0)
      s1 <- p1 * (1 - p1)
      grad <- colMeans(X * (s1 - s0))
      correction <- dx1 * s1 - dx0 * s0
      grad[[variable]] <- grad[[variable]] + mean(correction)
      if (length(interaction_terms)) {
        grad[[interaction_terms]] <- grad[[interaction_terms]] +
          mean(correction * as.numeric(evaluation$election_period))
      }
      variance <- as.numeric(crossprod(grad, V %*% grad))
      if (!is.finite(variance) || variance < -1e-10) stop("Invalid AME variance")
      se <- sqrt(max(variance, 0))
      results[[length(results) + 1L]] <- data.table::data.table(
        term = variable, election_period = e, estimate = estimate,
        std.error = se, conf.low = estimate - critical * se,
        conf.high = estimate + critical * se,
        contrast_value = increment
      )
    }
  }
  result <- data.table::rbindlist(results)
  result[, `:=`(AME_pp = 100 * estimate,
                AME_low_pp = 100 * conf.low,
                AME_high_pp = 100 * conf.high,
                AME_se_pp = 100 * std.error)]
  result
}

# A named linear combination of log-odds coefficients, with the same
# politician-clustered VCOV as the regression. Needed for an interpretable
# election / non-election feedback-slope comparison on the odds scale.
log_odds_slope <- function(fit, focal, election) {
  b <- stats::coef(fit)
  V <- stats::vcov(fit, vcov = ~politician_id)
  w <- setNames(rep(0, length(b)), names(b))
  w[[focal]] <- 1
  if (election == 1L) {
    interaction_names <- c(paste0(focal, ":election_period"),
                           paste0("election_period:", focal))
    interaction_term <- intersect(interaction_names, names(b))
    if (length(interaction_term) != 1L) stop("Cannot find election interaction coefficient")
    w[[interaction_term]] <- 1
  }
  beta <- sum(w * b)
  se <- sqrt(as.numeric(crossprod(w, V %*% w)))
  # Follow fixest's coefficient inference convention of G-1 cluster degrees
  # of freedom for this one-way clustered Wald interval.
  crit <- stats::qt(0.975, df = length(unique(d$politician_id)) - 1L)
  c(estimate = beta, se = se, low = beta - crit * se, high = beta + crit * se)
}

# AME evaluation sample: full estimation sample by default. Optional post-level
# subsampling is mainly for rapid exploratory runs with many predictions.
comparison_data <- function(fit, dat, max_posts = 0L) {
  used <- fixest::obs(fit)
  sub <- dat[used]
  if (max_posts > 0L && data.table::uniqueN(sub$post_id) > max_posts) {
    set.seed(2026)
    # Sample posts within election strata, not individual stacked topic rows.
    post_frame <- unique(sub[, .(post_id, election_period)])
    wanted <- max(1L, round(max_posts * mean(post_frame$election_period)))
    campaign <- post_frame[election_period == 1L, post_id]
    ordinary <- post_frame[election_period == 0L, post_id]
    n_campaign <- if (length(campaign)) min(wanted, length(campaign), max_posts) else 0L
    n_ordinary <- min(max_posts - n_campaign, length(ordinary))
    ids <- c(if (n_campaign) sample(campaign, n_campaign),
             if (n_ordinary) sample(ordinary, n_ordinary))
    sub <- sub[post_id %in% ids]
  }
  as.data.frame(sub)
}

# Fifteen topic-specific feedback slopes. Same selection, controls, and FE as A2;
# the only change is allowing the feedback slope to vary across topic indicators.
# fixest::i(topic_id, x) estimates one coefficient per topic (no omitted reference).
# Its coefficient names take the form topic_id::0:feedback_advantage_likes.
topic_names <- c(
  "Agriculture, Environment & Food", "Crime & Justice", "Culture",
  "Defence", "Economy & Business", "Education", "Climate & Energy",
  "EU", "Foreign Policy", "Health Care", "Immigration & Religion",
  "Infrastructure", "Labour", "Social Policy & Welfare",
  "Science & Technology"
)

topic_design_matrix <- function(dat, coef_names) {
  cols <- lapply(coef_names, function(term) {
    if (term %in% names(dat)) return(as.numeric(dat[[term]]))
    parts <- regmatches(term, regexec("^topic_id::([^:]+):([^:]+)$", term))[[1L]]
    if (length(parts) == 3L && parts[[3L]] %in% names(dat)) {
      return(as.numeric(as.character(dat$topic_id) == parts[[2L]]) *
               as.numeric(dat[[parts[[3L]]]]))
    }
    stop("Unexpected topic-specific model coefficient: ", term)
  })
  ans <- do.call(cbind, cols)
  colnames(ans) <- coef_names
  ans
}

# Standardized discrete probability contrasts for each topic separately.
# Confidence limits: conditional delta method with politician-clustered slope
# VCOV. Fitted politician/topic intercepts are held fixed, as elsewhere in 02.
topic_ames <- function(fit, evaluation, focal, increment, clusters) {
  beta <- stats::coef(fit)
  V <- stats::vcov(fit, vcov = ~politician_id)
  V <- V[names(beta), names(beta), drop = FALSE]
  eta <- as.numeric(stats::predict(fit, newdata = evaluation, type = "link"))
  if (length(eta) != nrow(evaluation) || any(!is.finite(eta))) {
    stop("Nonfinite predictions in topic-specific AMEs")
  }
  crit <- stats::qt(0.975, df = clusters - 1L)
  results <- vector("list", length(TOPIC_IDS))
  for (i in seq_along(TOPIC_IDS)) {
    topic <- TOPIC_IDS[[i]]
    idx <- which(as.character(evaluation$topic_id) == topic)
    if (!length(idx)) stop("No AME evaluation observations for topic ", topic)
    term <- paste0("topic_id::", topic, ":", focal)
    if (!term %in% names(beta)) stop("Missing topic slope: ", term)
    sub <- evaluation[idx, , drop = FALSE]
    p0 <- stats::plogis(eta[idx])
    p1 <- stats::plogis(eta[idx] + unname(beta[[term]]) * increment)
    effect <- mean(p1 - p0)
    s0 <- p0 * (1 - p0)
    s1 <- p1 * (1 - p1)
    design <- topic_design_matrix(sub, names(beta))
    grad <- colMeans(design * (s1 - s0))
    grad[[term]] <- grad[[term]] + increment * mean(s1)
    variance <- as.numeric(crossprod(grad, V %*% grad))
    if (!is.finite(variance) || variance < -1e-10) {
      stop("Invalid conditional topic AME variance for ", term)
    }
    se <- sqrt(max(variance, 0))

    # Direct test against fixest counterfactual predictions (small sample).
    check <- idx[unique(as.integer(round(seq(1, length(idx),
                                    length.out = min(length(idx), 6L)))))]
    orig <- evaluation[check, , drop = FALSE]
    changed <- orig
    changed[[focal]] <- changed[[focal]] + increment
    actual <- as.numeric(stats::predict(fit, newdata = changed, type = "response"))
    expected <- stats::plogis(eta[check] + unname(beta[[term]]) * increment)
    err <- max(abs(actual - expected))
    if (!is.finite(err) || err > 1e-7) {
      stop("Topic marginal-effect counterfactual check failed for ", topic,
           " (max difference ", signif(err, 4L), ")")
    }
    results[[i]] <- data.table(
      topic_id = as.integer(topic), topic = topic_names[as.integer(topic) + 1L],
      term = focal, contrast = "+1 SD", contrast_value = increment,
      estimate = effect, std.error = se,
      conf.low = effect - crit * se, conf.high = effect + crit * se,
      AME_pp = 100 * effect,
      AME_se_pp = 100 * se,
      AME_low_pp = 100 * (effect - crit * se),
      AME_high_pp = 100 * (effect + crit * se),
      evaluation_rows = length(idx),
      evaluation_posts = data.table::uniqueN(sub$post_id)
    )
  }
  rbindlist(results)
}

TOPIC_IDS <- as.character(0:14)
topic_coef_rows <- list()
topic_ame_rows <- list()
coef_rows <- list()
ame_rows <- list()
election_rows <- list()
diag_rows <- list()
for (feedback in feedback_types) {
  for (key in names(model_specs)) {
    spec <- model_specs[[key]]
    focal <- paste0(if (spec$kind == "advantage") "feedback_advantage_" else "engaging_issue_", feedback)
    model_id <- paste(feedback, key, sep = "_")
    form <- formula_for(spec, focal)
    message("\nFitting ", model_id, ": ", paste(deparse(form), collapse = ""))
    tic <- proc.time()[[3L]]
    fit <- fixest::feglm(form, data = d, family = stats::binomial(link = "logit"),
                        vcov = ~politician_id, notes = TRUE)
    fit_seconds <- proc.time()[[3L]] - tic
    b <- stats::coef(fit)
    ct <- as.matrix(fixest::coeftable(fit, vcov = ~politician_id))
    ci <- stats::confint(fit, vcov = ~politician_id, level = 0.95)
    coef_rows[[model_id]] <- data.table(
      feedback = feedback, model = key, term = names(b), estimate = unname(b),
      se_cluster = unname(ct[names(b), 2L]),
      p_cluster = unname(ct[names(b), 4L]),
      ci_low = unname(ci[names(b), 1L]),
      ci_high = unname(ci[names(b), 2L]),
      odds_ratio = exp(unname(b)),
      or_low = exp(unname(ci[names(b), 1L])),
      or_high = exp(unname(ci[names(b), 2L]))
    )
    diag_rows[[model_id]] <- data.table(
      feedback = feedback, model = key, formula = paste(deparse(form), collapse = ""),
      nobs = stats::nobs(fit), n_posts = data.table::uniqueN(d$post_id[fixest::obs(fit)]),
      n_politicians = data.table::uniqueN(d$politician_id),
      AIC = stats::AIC(fit), BIC = stats::BIC(fit),
      logLik = as.numeric(stats::logLik(fit)), fit_seconds = fit_seconds
    )

    # Main effects: all slopes in controlled models; feedback alone in baseline.
    focal_terms <- c(focal, if (spec$controls && !spec$election)
      c("own_topic_share", "other_topic_share"))
    # Election models need feedback AMEs by election period, not control AMEs.
    if (spec$election) focal_terms <- focal
    eval_data <- comparison_data(fit, d, max_posts = ame_posts)
    am <- get_ames(fit, eval_data, focal_terms, sd_values,
                   group_by_election = spec$election)
    am[, `:=`(feedback = feedback, model = key,
              contrast = ifelse(startsWith(term, "engaging_issue_"), "0 to 1", "+1 SD"),
              evaluation_rows = nrow(eval_data),
              evaluation_posts = data.table::uniqueN(eval_data$post_id))]
    if (!spec$election) {
      am[, election_period := NA_integer_]
    }
    ame_rows[[model_id]] <- am[, .(feedback, model, term, election_period,
                                   contrast, contrast_value, estimate, std.error,
                                   conf.low, conf.high, AME_pp, AME_se_pp,
                                   AME_low_pp, AME_high_pp, evaluation_rows, evaluation_posts)]

    if (spec$election) {
      for (e in c(0L, 1L)) {
        slope <- log_odds_slope(fit, focal, e)
        delta <- sd_values[[focal]]
        election_rows[[paste(model_id, e, sep = "_")]] <- data.table(
          feedback = feedback, model = key, term = focal,
          election_period = e, contrast_value = delta,
          estimate = slope[["estimate"]], se_cluster = slope[["se"]],
          ci_low = slope[["low"]], ci_high = slope[["high"]],
          odds_ratio_1sd = exp(delta * slope[["estimate"]]),
          or_low_1sd = exp(delta * slope[["low"]]),
          or_high_1sd = exp(delta * slope[["high"]])
        )
      }
    }
    message(model_id, ": N=", stats::nobs(fit), ", fit ", round(fit_seconds, 1),
            "s, counterfactual AMEs from fixest; bootstrap CIs added later if requested")
    rm(fit, eval_data, am, b, ct, ci)
    invisible(gc(verbose = FALSE))
  }

  # Topic-specific model T1: separate continuous feedback slope for each of 15
  # substantive topics, with identical controls and fixed effects to model A2.
  focal <- paste0("feedback_advantage_", feedback)
  model_id <- paste0(feedback, "_T1")
  form <- stats::as.formula(paste0(
    "y ~ i(topic_id, ", focal,
    ") + own_topic_share + other_topic_share | politician_id + topic_id"
  ))
  message("\nFitting ", model_id, ": ", paste(deparse(form), collapse = ""))
  tic <- proc.time()[[3L]]
  fit <- fixest::feglm(form, data = d, family = stats::binomial(link = "logit"),
                      vcov = ~politician_id, notes = TRUE)
  fit_seconds <- proc.time()[[3L]] - tic
  b <- stats::coef(fit)
  ct <- as.matrix(fixest::coeftable(fit, vcov = ~politician_id))
  ci <- stats::confint(fit, vcov = ~politician_id, level = 0.95)
  delta <- unname(sd_values[[focal]])
  topic_coef_rows[[feedback]] <- rbindlist(lapply(TOPIC_IDS, function(topic) {
    term <- paste0("topic_id::", topic, ":", focal)
    if (!term %in% names(b)) stop("Missing topic slope in ", model_id, ": ", term)
    estimate <- unname(b[[term]])
    low <- unname(ci[term, 1L])
    high <- unname(ci[term, 2L])
    data.table(
      feedback = feedback, model = "T1", topic_id = as.integer(topic),
      topic = topic_names[as.integer(topic) + 1L], term = term,
      estimate = estimate, se_cluster = unname(ct[term, 2L]),
      p_cluster = unname(ct[term, 4L]),
      ci_low = low, ci_high = high, feedback_sd = delta,
      odds_ratio_1sd = exp(delta * estimate),
      or_low_1sd = exp(delta * low), or_high_1sd = exp(delta * high)
    )
  }))
  # Export T1 attention-control coefficients alongside its 15 topic slopes.
  # These are already estimated; this adds rows to the existing coefficient CSV
  # without changing the model, coefficients, or uncertainty calculations.
  control_terms <- c("own_topic_share", "other_topic_share")
  if (!all(control_terms %in% names(b))) {
    stop("T1 control coefficients absent from ", model_id)
  }
  coef_rows[[model_id]] <- data.table(
    feedback = feedback, model = "T1", term = control_terms,
    estimate = unname(b[control_terms]),
    se_cluster = unname(ct[control_terms, 2L]),
    p_cluster = unname(ct[control_terms, 4L]),
    ci_low = unname(ci[control_terms, 1L]),
    ci_high = unname(ci[control_terms, 2L]),
    odds_ratio = exp(unname(b[control_terms])),
    or_low = exp(unname(ci[control_terms, 1L])),
    or_high = exp(unname(ci[control_terms, 2L]))
  )
  used <- fixest::obs(fit)
  diag_rows[[model_id]] <- data.table(
    feedback = feedback, model = "T1", formula = paste(deparse(form), collapse = ""),
    nobs = stats::nobs(fit), n_posts = data.table::uniqueN(d$post_id[used]),
    n_politicians = data.table::uniqueN(d$politician_id[used]),
    AIC = stats::AIC(fit), BIC = stats::BIC(fit),
    logLik = as.numeric(stats::logLik(fit)), fit_seconds = fit_seconds
  )
  eval_data <- comparison_data(fit, d, max_posts = ame_posts)
  am <- topic_ames(fit, eval_data, focal, delta,
                   data.table::uniqueN(d$politician_id[used]))
  am[, `:=`(feedback = feedback, model = "T1")]
  topic_ame_rows[[feedback]] <- am
  message(model_id, ": N=", stats::nobs(fit),
          ", fit ", round(fit_seconds, 1), "s, 15 topic-specific effects")
  rm(fit, eval_data, am, b, ct, ci)
  invisible(gc(verbose = FALSE))
}

coefs <- rbindlist(coef_rows)
ames <- rbindlist(ame_rows, fill = TRUE)
slopes <- rbindlist(election_rows)
diags <- rbindlist(diag_rows)
topic_effects_out <- rbindlist(topic_coef_rows)
topic_ames_out <- rbindlist(topic_ame_rows)

# A nonparametric politician-cluster bootstrap refits all seven models
# for each selected feedback type using shared politician draws.
# Weights count how often each politician was sampled: using frequency weights
# is algebraically equivalent to duplicating that politician's entire cluster,
# and uses much less memory than expanding the full stacked sample.
#
# Crucially, both election conditions in each draw are predicted on the SAME
# (cluster-resampled, frequency-weighted) reference observations.  This lets
# the bootstrap reflect sampling variation in both coefficients (including
# politician/topic FE) and the reference covariate distribution.  The ORIGINAL
# full-sample SD increments are held fixed across all replicates.
bootstrap_ame_rows <- list()
bootstrap_contrasts <- list()
if (bootstrap_reps > 0L) {
  message("\\nBOOTSTRAP: ", bootstrap_reps, " politician-cluster resamples, ",
          if (reuse_bootstrap) "12 refits per resample (plus nine archive-validation refits at each endpoint)." else
            paste(7L * length(feedback_types), "logistic refits per resample."))
  message("The analytical sample and +1 SD increments are held fixed; within each resample",
          " election AMEs use identical reference observations with E set to 0/1.")
  politician_levels <- levels(d$politician_id)
  G <- length(politician_levels)
  if (G < 3L) stop("Insufficient politician clusters for bootstrap")
  set.seed(bootstrap_seed)

  prior_draws <- NULL
  draw_keys <- c("replicate", "feedback", "model", "term", "comparison", "election_period", "topic_id")
  old_models <- c("A2", "E2", "T1")
  audit_reps <- c(1L, bootstrap_reps)
  if (reuse_bootstrap) {
    # Bootstrap reuse requires identical input data and model code; the archive
    # is not authenticated by a dataset hash. Validate the seed, full-sample
    # estimates, diagnostics, SDs, and draw keys before reuse.
    read_prior <- function(name) data.table::fread(file.path(reuse_dir, name), showProgress = FALSE)
    summary_path <- file.path(reuse_dir, "stacked_model_summary.md")
    summary_lines <- readLines(summary_path, warn = FALSE)
    if (!any(grepl(sprintf("seed %d,", bootstrap_seed), summary_lines, fixed = TRUE)) &&
        !any(grepl(sprintf("seed %d)", bootstrap_seed), summary_lines, fixed = TRUE))) {
      stop("Prior run summary does not confirm the requested bootstrap seed.")
    }
    check_equal <- function(current, previous, keys, values, label) {
      cur <- data.table::copy(current[, c(keys, values), with = FALSE])
      old <- data.table::copy(previous[, c(keys, values), with = FALSE])
      if (anyDuplicated(cur, by = keys) || anyDuplicated(old, by = keys)) stop("Duplicate keys: ", label)
      data.table::setorderv(cur, keys); data.table::setorderv(old, keys)
      if (nrow(cur) != nrow(old)) stop("Different row counts: ", label)
      for (key in keys) {
        if (!identical(as.character(cur[[key]]), as.character(old[[key]]))) stop("Different keys: ", label, "/", key)
      }
      for (value in values) {
        if (!isTRUE(all.equal(as.numeric(cur[[value]]), as.numeric(old[[value]]), tolerance = 1e-8))) {
          stop("Prior/current results disagree: ", label, "/", value)
        }
      }
    }
    check_equal(sd_out, read_prior("stacked_standard_deviations.csv"), "term", c("sd", "n"), "SDs")
    check_equal(coefs[model %in% old_models], read_prior("stacked_coefficients.csv")[model %in% old_models],
                c("feedback", "model", "term"), c("estimate", "se_cluster"), "coefficients")
    check_equal(topic_effects_out, read_prior("stacked_topic_effects.csv"),
                c("feedback", "model", "topic_id", "term"), c("estimate", "se_cluster"), "topic coefficients")
    check_equal(ames[model %in% old_models], read_prior("stacked_average_comparisons.csv")[model %in% old_models],
                c("feedback", "model", "term", "election_period"), "estimate", "pooled/election AMEs")
    check_equal(topic_ames_out, read_prior("stacked_topic_average_comparisons.csv"),
                c("feedback", "model", "topic_id", "term"), "estimate", "topic AMEs")
    check_equal(diags[model %in% old_models], read_prior("stacked_diagnostics.csv")[model %in% old_models],
                c("feedback", "model"), c("nobs", "n_posts", "n_politicians"), "model sample sizes")
    prior_draws <- read_prior("stacked_bootstrap_draws.csv")
    required <- c(draw_keys, "estimate")
    if (!all(required %in% names(prior_draws))) stop("Prior draws lack required columns.")
    prior_draws <- prior_draws[, required, with = FALSE]
    if (any(!is.finite(prior_draws$estimate)) || anyDuplicated(prior_draws, by = draw_keys) ||
        !setequal(prior_draws$replicate, seq_len(bootstrap_reps)) ||
        !setequal(prior_draws$model, old_models) || !setequal(prior_draws$feedback, feedback_types) ||
        nrow(prior_draws) != 63L * bootstrap_reps) stop("Bootstrap archive must contain complete A2/E2/T1 draws.")
    template <- prior_draws[replicate == 1L, setdiff(draw_keys, "replicate"), with = FALSE]
    group_keys <- setdiff(draw_keys, "replicate")
    expected <- merge(data.table(replicate = seq_len(bootstrap_reps), join_id = 1L),
                      cbind(template, join_id = 1L), by = "join_id", allow.cartesian = TRUE)[, join_id := NULL]
    if (nrow(template) != 63L || nrow(prior_draws[!expected, on = draw_keys]) != 0L ||
        nrow(expected[!prior_draws, on = draw_keys]) != 0L) stop("Prior draw keys differ across replications.")
    data.table::setkeyv(prior_draws, "replicate")
    message("Prior A2/E2/T1 point estimates, seed, sample diagnostics and draw keys validated. ",
            "First and last replications will be re-estimated to audit the shared sampling sequence.")
  }

  # Validate every coefficient and prediction; fail rather than silently pool
  # incomplete replications. Intermediate drawings are checkpointed by batch.
  weighted_effect <- function(eta, coefficient, increment, weights) {
    stats::weighted.mean(stats::plogis(eta + coefficient * increment) -
                         stats::plogis(eta), w = weights)
  }

  bootstrap_once <- function(b, boot_data, feedback) {
    focal <- paste0("feedback_advantage_", feedback)
    increment <- unname(sd_values[[focal]])
    weights <- boot_data$boot_weight
    records <- list()
    if (!reuse_bootstrap || b %in% audit_reps) {
      formula_a2 <- formula_for(model_specs$A2, focal)
      fit_a2 <- fixest::feglm(formula_a2, data = boot_data,
                               family = stats::binomial(link = "logit"),
                               weights = ~boot_weight, notes = FALSE)
      if (stats::nobs(fit_a2) != nrow(boot_data)) stop("A2 bootstrap dropped observations")
      eta <- as.numeric(stats::predict(fit_a2, newdata = boot_data, type = "link"))
      beta <- stats::coef(fit_a2)
      for (term in c(focal, "own_topic_share", "other_topic_share")) {
        estimate <- weighted_effect(eta, unname(beta[[term]]),
                                    unname(sd_values[[term]]), weights)
        records[[length(records) + 1L]] <- data.table(
          replicate = b, feedback = feedback, model = "A2", term = term,
          comparison = "main", election_period = NA_integer_,
          topic_id = NA_integer_, estimate = estimate)
      }
      rm(fit_a2, eta, beta)
    }

    # Additional pooled and alternative-feedback models, same resample.
    for (model in c("A1", "B1", "B2")) {
      spec <- model_specs[[model]]
      xvar <- paste0(if (spec$kind == "indicator") "engaging_issue_" else
                     "feedback_advantage_", feedback)
      fit_extra <- fixest::feglm(formula_for(spec, xvar), data = boot_data,
                                  family = stats::binomial(link = "logit"),
                                  weights = ~boot_weight, notes = FALSE)
      if (stats::nobs(fit_extra) != nrow(boot_data)) stop(model, " bootstrap dropped observations")
      eta <- as.numeric(stats::predict(fit_extra, newdata = boot_data, type = "link"))
      beta <- stats::coef(fit_extra)
      for (term in c(xvar, if (spec$controls) c("own_topic_share", "other_topic_share"))) {
        if (startsWith(term, "engaging_issue_")) {
          x <- boot_data[[term]]
          slope <- unname(beta[[term]])
          estimate <- stats::weighted.mean(
            stats::plogis(eta + slope * (1 - x)) -
            stats::plogis(eta - slope * x), w = weights)
          if (b == 1L) {
            check <- seq_len(min(12L, nrow(boot_data)))
            lo <- hi <- as.data.frame(boot_data[check])
            lo[[term]] <- 0; hi[[term]] <- 1
            observed <- as.numeric(stats::predict(fit_extra, newdata = hi, type = "response")) -
                        as.numeric(stats::predict(fit_extra, newdata = lo, type = "response"))
            expected <- stats::plogis(eta[check] + slope * (1 - x[check])) -
                        stats::plogis(eta[check] - slope * x[check])
            if (max(abs(observed - expected)) > 1e-7) stop("Binary bootstrap prediction check failed")
          }
        } else {
          estimate <- weighted_effect(eta, unname(beta[[term]]),
                                      unname(sd_values[[term]]), weights)
        }
        records[[length(records) + 1L]] <- data.table(
          replicate = b, feedback = feedback, model = model, term = term,
          comparison = "main", election_period = NA_integer_,
          topic_id = NA_integer_, estimate = estimate)
      }
      rm(fit_extra, eta, beta)
    }


    for (model in if (reuse_bootstrap && !(b %in% audit_reps)) "E1" else c("E1", "E2")) {
      fit_e2 <- fixest::feglm(formula_for(model_specs[[model]], focal), data = boot_data,
                               family = stats::binomial(link = "logit"),
                               weights = ~boot_weight, notes = FALSE)
      if (stats::nobs(fit_e2) != nrow(boot_data)) stop(model, " bootstrap dropped observations")
      eta <- as.numeric(stats::predict(fit_e2, newdata = boot_data, type = "link"))
      beta <- stats::coef(fit_e2)
      inter_term <- intersect(c(paste0(focal, ":election_period"),
                                paste0("election_period:", focal)), names(beta))
      if (length(inter_term) != 1L) stop("Missing election interaction")
      inter_beta <- unname(beta[[inter_term]])
      e_actual <- boot_data$election_period
      x <- boot_data[[focal]]
      election_ames <- numeric(2)
      for (e in 0:1) {
        # Algebraically identical to predicting on newdata where election=e.
        eta_e <- eta + (e - e_actual) *
          (unname(beta[["election_period"]]) + inter_beta * x)
        if (b == 1L) {
          check <- unique(as.integer(round(seq_len(min(12L, nrow(boot_data))))))
          counterfactual <- as.data.frame(boot_data[check])
          counterfactual$election_period <- e
          direct <- as.numeric(stats::predict(fit_e2, newdata = counterfactual,
                                               type = "link"))
          if (max(abs(direct - eta_e[check])) > 1e-7) {
            stop(model, " bootstrap counterfactual prediction cross-check failed")
          }
        }
        election_ames[e + 1L] <- weighted_effect(
          eta_e, unname(beta[[focal]]) + e * inter_beta, increment, weights)
        records[[length(records) + 1L]] <- data.table(
          replicate = b, feedback = feedback, model = model, term = focal,
          comparison = "period", election_period = e,
          topic_id = NA_integer_, estimate = election_ames[e + 1L])
      }
      if (model == "E2") records[[length(records) + 1L]] <- data.table(
        replicate = b, feedback = feedback, model = model, term = focal,
        comparison = "difference", election_period = NA_integer_,
        topic_id = NA_integer_, estimate = election_ames[2L] - election_ames[1L])
      rm(fit_e2, eta, beta)
    }

    if (!reuse_bootstrap || b %in% audit_reps) {
      topic_formula <- stats::as.formula(paste0(
        "y ~ i(topic_id, ", focal,
        ") + own_topic_share + other_topic_share | politician_id + topic_id"))
      fit_t1 <- fixest::feglm(topic_formula, data = boot_data,
                               family = stats::binomial(link = "logit"),
                               weights = ~boot_weight, notes = FALSE)
      if (stats::nobs(fit_t1) != nrow(boot_data)) stop("T1 bootstrap dropped observations")
      eta <- as.numeric(stats::predict(fit_t1, newdata = boot_data, type = "link"))
      beta <- stats::coef(fit_t1)
      for (topic in TOPIC_IDS) {
        term <- paste0("topic_id::", topic, ":", focal)
        if (!(term %in% names(beta))) stop("Missing bootstrap topic coefficient: ", term)
        idx <- which(as.character(boot_data$topic_id) == topic)
        if (!length(idx)) stop("Empty bootstrap topic: ", topic)
        estimate <- weighted_effect(eta[idx], unname(beta[[term]]),
                                    increment, weights[idx])
        records[[length(records) + 1L]] <- data.table(
          replicate = b, feedback = feedback, model = "T1", term = focal,
          comparison = "topic", election_period = NA_integer_,
          topic_id = as.integer(topic), estimate = estimate)
      }
      rm(fit_t1, eta, beta)
    }
    data.table::rbindlist(records)
  }

  # Generate resamples centrally using a fixed seed, so replication numbers
  # correspond to the same politician draws regardless of worker scheduling.
  sampled_counts <- lapply(seq_len(bootstrap_reps), function(b) {
    tabulate(sample.int(G, size = G, replace = TRUE), nbins = G)
  })
  politician_index <- as.integer(d$politician_id)
  expected_rows <- (1L + 3L + 1L + 3L + 2L + 3L + length(TOPIC_IDS)) * length(feedback_types)

  bootstrap_replication <- function(b) {
    chosen <- sampled_counts[[b]][politician_index]
    retained <- chosen > 0L
    boot_data <- data.table::copy(d[retained])
    boot_data[, boot_weight := chosen[retained]]

    # Fits for each feedback type run SEQUENTIALLY inside each replication.
    # Different replications run in independent worker processes.
    result <- data.table::rbindlist(lapply(feedback_types, function(feedback) {
      bootstrap_once(b, boot_data, feedback)
    }))
    if (reuse_bootstrap) {
      existing <- prior_draws[.(b)]
      if (b %in% audit_reps) {
        # Audit endpoints against fresh fits on the same centrally generated draw.
        check_equal(result[model %in% old_models], existing, draw_keys, "estimate", paste("replication", b))
      }
      result <- rbindlist(list(result[!(model %in% old_models)], existing), use.names = TRUE)
    }
    if (nrow(result) != expected_rows || anyNA(result$estimate) ||
        any(!is.finite(result$estimate)) ||
        !identical(unique(result$replicate), as.integer(b))) {
      stop("Incomplete or invalid bootstrap replication: ", b)
    }
    result
  }

  # Checkpoint after every batch. Workers never write the same output file:
  # the parent gathers the completed replications and writes atomically.
  batch_size <- max(25L, bootstrap_workers)
  checkpoints <- seq.int(1L, bootstrap_reps, by = batch_size)
  message("Parallel bootstrap: ", bootstrap_workers,
          " independent workers, ", threads, " fit thread(s) per worker; ",
          "checkpoint batch size ", batch_size)
  for (start in checkpoints) {
    ids <- seq.int(start, min(start + batch_size - 1L, bootstrap_reps))
    if (bootstrap_workers > 1L) {
      batch <- parallel::mclapply(
        ids, bootstrap_replication,
        mc.cores = min(bootstrap_workers, length(ids)),
        mc.preschedule = TRUE, mc.set.seed = FALSE
      )
    } else {
      batch <- lapply(ids, bootstrap_replication)
    }

    failed <- which(vapply(batch, inherits, logical(1L), "try-error"))
    if (length(failed)) {
      stop("Bootstrap worker failure at replication(s): ",
           paste(ids[failed], collapse = ", "), ". Last checkpoint is intact.")
    }
    bad_size <- which(vapply(batch, nrow, integer(1L)) != expected_rows)
    if (length(bad_size)) {
      stop("Incomplete bootstrap results at replication(s): ",
           paste(ids[bad_size], collapse = ", "))
    }
    bootstrap_ame_rows <- c(bootstrap_ame_rows, batch)
    checkpoint <- file.path(out_dir, "stacked_bootstrap_draws.csv")
    temporary <- paste0(checkpoint, ".tmp")
    data.table::fwrite(data.table::rbindlist(bootstrap_ame_rows), temporary)
    if (!file.rename(temporary, checkpoint)) {
      stop("Could not replace bootstrap checkpoint: ", checkpoint)
    }
    message("Bootstrap draw ", max(ids), "/", bootstrap_reps,
            " completed and saved (", bootstrap_workers, " workers)")
    rm(batch)
    invisible(gc(verbose = FALSE))
  }
  bootstrap_draws <- data.table::rbindlist(bootstrap_ame_rows)
  stopifnot(all(is.finite(bootstrap_draws$estimate)))
  boot_ci <- function(draws) {
    if (length(draws) != bootstrap_reps) {
      stop("Wrong number of bootstrap estimates: expected ", bootstrap_reps,
           ", found ", length(draws))
    }
    c(low = unname(stats::quantile(draws, 0.025)),
      high = unname(stats::quantile(draws, 0.975)),
      se = stats::sd(draws))
  }

  # Report full-sample point estimates with full-refit bootstrap confidence
  # intervals and standard errors.
  ames[, ci_method := "conditional_delta_cluster"]
  topic_ames_out[, ci_method := "conditional_delta_cluster"]
  for (idx in seq_len(nrow(ames))) {
    row <- ames[idx]
    cmp <- if (is.na(row$election_period)) "main" else "period"
    selected <- bootstrap_draws[
      feedback == row$feedback & model == row$model & term == row$term & comparison == cmp]
    if (!is.na(row$election_period)) selected <- selected[election_period == row$election_period]
    if (anyDuplicated(selected$replicate) ||
        !setequal(selected$replicate, seq_len(bootstrap_reps))) {
      stop("Missing/duplicate bootstrap draws for ", row$feedback, "/", row$model, "/", row$term)
    }
    interval <- boot_ci(selected$estimate)
    data.table::set(ames, i = idx, j = "conf.low", value = interval[["low"]])
    data.table::set(ames, i = idx, j = "conf.high", value = interval[["high"]])
    data.table::set(ames, i = idx, j = "std.error", value = interval[["se"]])
    data.table::set(ames, i = idx, j = "ci_method", value = "politician_cluster_bootstrap_percentile")
  }
  for (feedback in feedback_types) {
    focal <- paste0("feedback_advantage_", feedback)
    for (topic in TOPIC_IDS) {
      selected <- bootstrap_draws$estimate[
        bootstrap_draws$feedback == feedback & bootstrap_draws$model == "T1" &
        bootstrap_draws$comparison == "topic" & bootstrap_draws$topic_id == as.integer(topic)]
      interval <- boot_ci(selected)
      idx <- which(topic_ames_out$feedback == feedback &
                     topic_ames_out$topic_id == as.integer(topic))
      if (length(idx) != 1L) stop("Missing T1 point estimate for ", feedback, "/", topic)
      for (nm in c("conf.low", "conf.high", "std.error")) {
        src <- c("conf.low" = "low", "conf.high" = "high", "std.error" = "se")[[nm]]
        data.table::set(topic_ames_out, i = idx, j = nm, value = interval[[src]])
      }
      data.table::set(topic_ames_out, i = idx, j = "ci_method", value =
                        "politician_cluster_bootstrap_percentile")
    }
    deltas <- bootstrap_draws$estimate[
      bootstrap_draws$feedback == feedback & bootstrap_draws$model == "E2" &
      bootstrap_draws$comparison == "difference"]
    interval <- boot_ci(deltas)
    e0 <- ames$estimate[
      ames$feedback == feedback & ames$model == "E2" &
      ames$election_period == 0L]
    e1 <- ames$estimate[
      ames$feedback == feedback & ames$model == "E2" &
      ames$election_period == 1L]
    if (length(e0) != 1L || length(e1) != 1L) stop("Missing E2 AME pair")
    point <- e1 - e0
    # Approximate two-sided centered-bootstrap test under H0: AME_1-AME_0=0.
    # Resampled deviations around the original point approximate the null law.
    p_boot <- (1 + sum(abs(deltas - point) >= abs(point))) /
      (bootstrap_reps + 1)
    bootstrap_contrasts[[feedback]] <- data.table(
      feedback = feedback, model = "E2", term = focal,
      contrast = "during minus outside", estimate = point,
      std.error = interval[["se"]], conf.low = interval[["low"]],
      conf.high = interval[["high"]], AME_difference_pp = 100 * point,
      AME_se_pp = 100 * interval[["se"]],
      AME_low_pp = 100 * interval[["low"]],
      AME_high_pp = 100 * interval[["high"]], p_boot = p_boot,
      bootstrap_reps = bootstrap_reps,
      ci_method = "politician_cluster_bootstrap_percentile",
      test_method = "two_sided_centered_bootstrap")
  }
  # Convert all AME inference back to percentage-point columns.
  ames[, `:=`(AME_low_pp = 100 * conf.low, AME_high_pp = 100 * conf.high,
              AME_se_pp = 100 * std.error)]
  topic_ames_out[, `:=`(AME_low_pp = 100 * conf.low,
                        AME_high_pp = 100 * conf.high, AME_se_pp = 100 * std.error)]
  fwrite(rbindlist(bootstrap_contrasts),
         file.path(out_dir, "stacked_election_ame_differences.csv"))
  message("Bootstrap intervals and E2 probability-scale tests added to CSVs")
} else {
  ames[, ci_method := "conditional_delta_cluster"]
  topic_ames_out[, ci_method := "conditional_delta_cluster"]
  # Remove bootstrap-only outputs when estimation is run without bootstrap,
  # preventing them from being paired with non-bootstrap model results.
  old_differences <- file.path(out_dir, "stacked_election_ame_differences.csv")
  if (file.exists(old_differences)) file.remove(old_differences)
  old_draws <- file.path(out_dir, "stacked_bootstrap_draws.csv")
  if (file.exists(old_draws)) file.remove(old_draws)
}

ames[, bootstrap_reps := ifelse(ci_method == "politician_cluster_bootstrap_percentile",
                                  bootstrap_reps, 0L)]
topic_ames_out[, bootstrap_reps := ifelse(ci_method == "politician_cluster_bootstrap_percentile",
                                            bootstrap_reps, 0L)]

fwrite(coefs, file.path(out_dir, "stacked_coefficients.csv"))
fwrite(ames, file.path(out_dir, "stacked_average_comparisons.csv"))
fwrite(slopes, file.path(out_dir, "stacked_election_slopes.csv"))
fwrite(diags, file.path(out_dir, "stacked_diagnostics.csv"))
fwrite(topic_effects_out, file.path(out_dir, "stacked_topic_effects.csv"))
fwrite(topic_ames_out, file.path(out_dir, "stacked_topic_average_comparisons.csv"))
# A dedicated table of the election interaction Wald tests (log-odds scale).
interaction_rows <- coefs[
  model %in% c("E1", "E2") & grepl(":election_period|election_period:", term)
]
interaction_rows[, `:=`(
  feedback_sd = sd_values[paste0("feedback_advantage_", feedback)],
  or_ratio_1sd = exp(estimate * sd_values[paste0("feedback_advantage_", feedback)]),
  or_ratio_low_1sd = exp(ci_low * sd_values[paste0("feedback_advantage_", feedback)]),
  or_ratio_high_1sd = exp(ci_high * sd_values[paste0("feedback_advantage_", feedback)])
)]
fwrite(interaction_rows, file.path(out_dir, "stacked_election_interactions.csv"))

# Concise comparison for human review; all numeric results remain in CSV files.
lines <- c(
  "# Stacked logistic models — feedback, attention, and election interactions", "",
  "All models: politician and topic fixed effects; politician-clustered standard errors.",
  "A1/B1: feedback only. A2/B2: add own recent attention and other politicians' popularity.",
  "E1/E2: continuous feedback advantage × election-period interaction, without/with controls.",
  "T1: continuous feedback advantage has separate slopes for each substantive topic, with both controls.",
  "Election periods: 2011-08-26 to 2011-09-15, 2015-05-27 to 2015-06-18 (UTC dates).", "",
  "| Feedback | Model | Rows | AIC | Fit (seconds) |",
  "|---|---|---:|---:|---:|"
)
for (i in seq_len(nrow(diags))) {
  r <- diags[i]
  lines <- c(lines, sprintf("| %s | %s | %s | %.1f | %.1f |",
                            r$feedback, r$model, format(r$nobs, big.mark = ",", scientific = FALSE),
                            r$AIC, r$fit_seconds))
}
lines <- c(lines, "", "AMEs use counterfactual `fixest::predict()` probability contrasts.",
  "Continuous contrasts increase each observed value by its full-sample SD; binary contrasts compare 0 to 1.",
  "Topic-specific AMEs average within each topic; plots rank topics by likes AME.",
  "Election AMEs set election status to 0/1 for the SAME reference observations, rather than averaging separately over observed periods.",
  if (bootstrap_reps > 0L)
    sprintf("All model AMEs: %d politician-cluster bootstrap replications (seed %d, %d parallel workers, %d fitting threads/worker), percentile 95%% CIs including refitted fixed effects; election AME differences get two-sided centered-bootstrap p-values.", bootstrap_reps, bootstrap_seed, bootstrap_workers, threads)
  else "AME CIs: conditional clustered delta method (fixed-effect uncertainty excluded). For publication, use --bootstrap-reps=1000.",
  if (reuse_bootstrap) paste("Reused A2/E2/T1 draws from", reuse_dir, "after source-run validation and endpoint audits.") else "All bootstrap draws computed in this run (if enabled).",
  if (ame_posts > 0L) sprintf("AMEs evaluated on an approximately %d-post stratified subsample (models fitted on full data).", ame_posts)
  else "AMEs evaluated on the full retained estimation sample.")
writeLines(lines, file.path(out_dir, "stacked_model_summary.md"))
message("\nSaved results to ", normalizePath(out_dir))
