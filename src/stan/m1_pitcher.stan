// m1_pitcher.stan
data {
  int<lower=1> N;
  vector[N] ybar;
  vector<lower=0>[N] inv_sqrt_n;

  vector[N] season_t;
  vector[N] age_c;
  vector[N] age_c2;

  int<lower=1> B;
  array[N] int<lower=1, upper=B> batter_idx;

  int<lower=1> P;                 // pitchers
  array[N] int<lower=1, upper=P> pitcher_idx;

  int<lower=1> L;                 // levels (1 = MLB baseline)
  array[N] int<lower=1, upper=L> level_id;
}

parameters {
  real alpha;
  real beta_t;
  real beta_age1;
  real beta_age2;
  vector[L-1] beta_level;

  // random intercepts (non-centered)
  vector[B] z_batter;
  real<lower=0> tau_batter;

  vector[P] z_pitcher;
  real<lower=0> tau_pitcher;

  real<lower=1e-6> sigma;
}

transformed parameters {
  vector[B] b_batter  = tau_batter  * z_batter;
  vector[P] b_pitcher = tau_pitcher * z_pitcher;
}

model {
  // priors
  alpha       ~ normal(89, 5);
  beta_t      ~ normal(0, 1);
  beta_age1   ~ normal(0, 1);
  beta_age2   ~ normal(0, 1);
  beta_level  ~ normal(0, 1);

  tau_batter  ~ normal(0, 5);  z_batter  ~ normal(0, 1);
  tau_pitcher ~ normal(0, 3);  z_pitcher ~ normal(0, 1);

  sigma       ~ normal(0, 8);

  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    real mu  = alpha
             + b_batter[batter_idx[n]]
             + b_pitcher[pitcher_idx[n]]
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
              + b_batter[batter_idx[n]]
              + b_pitcher[pitcher_idx[n]]
              + beta_t    * season_t[n]
              + beta_age1 * age_c[n]
              + beta_age2 * age_c2[n]
              + lvl;
  }
}