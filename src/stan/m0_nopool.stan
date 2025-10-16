// m0_nopool.stan — M0 without batter random effects (no pooling)
data {
  int<lower=1> N;
  vector[N] ybar;
  vector<lower=0>[N] inv_sqrt_n;

  vector[N] season_t;
  vector[N] age_c;
  vector[N] age_c2;

  int<lower=1> B;
  array[N] int<lower=1, upper=B> batter_idx;

  int<lower=1> L;                 // 1 = MLB baseline
  array[N] int<lower=1, upper=L> level_id;
}

parameters {
  real alpha;
  real beta_t;
  real beta_age1;
  real beta_age2;
  vector[L-1] beta_level;

  real<lower=1e-6> sigma;
}

model {
  // priors
  alpha      ~ normal(89, 5);
  beta_t     ~ normal(0, 1);
  beta_age1  ~ normal(0, 1);
  beta_age2  ~ normal(0, 1);
  beta_level ~ normal(0, 1);
  sigma      ~ normal(0, 8);      // half-normal via <lower=0>

  // likelihood
  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    real mu  = alpha
             + beta_t    * season_t[n]
             + beta_age1 * age_c[n]
             + beta_age2 * age_c2[n]
             + lvl;
    ybar[n] ~ normal(mu, sigma * inv_sqrt_n[n]);
  }
}

generated quantities {
  vector[N] mu_hat;
  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    mu_hat[n] = alpha
              + beta_t    * season_t[n]
              + beta_age1 * age_c[n]
              + beta_age2 * age_c2[n]
              + lvl;
  }
}