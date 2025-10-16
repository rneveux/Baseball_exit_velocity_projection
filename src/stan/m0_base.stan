// m0_base.stan
data {
  int<lower=1> N;                 // grouped cells
  vector[N] ybar;                 // mean EV per cell
  vector<lower=0>[N] inv_sqrt_n;  // 1/sqrt(n_obs per cell)

  vector[N] season_t;             // season - reference (e.g., Y+1 -> 0)
  vector[N] age_c;                // age - age_center
  vector[N] age_c2;               // (age - age_center)^2

  int<lower=1> B;                 // batters
  array[N] int<lower=1, upper=B> batter_idx;

  int<lower=1> L;                 // levels (1 = MLB baseline)
  array[N] int<lower=1, upper=L> level_id;
}

parameters {
  real alpha;                     // global intercept (MLB baseline)
  real beta_t;                    // linear time trend
  real beta_age1;                 // age
  real beta_age2;                 // age^2
  vector[L-1] beta_level;         // offsets vs MLB for levels 2..L

  // batter random intercepts (non-centered)
  vector[B] z_batter;
  real<lower=0> tau_batter;

  real<lower=1e-6> sigma;         // per-hit residual sd
}

transformed parameters {
  vector[B] b_batter = tau_batter * z_batter;
}

model {
  // priors
  alpha      ~ normal(89, 5);
  beta_t     ~ normal(0, 1);
  beta_age1  ~ normal(0, 1);
  beta_age2  ~ normal(0, 1);
  beta_level ~ normal(0, 1);

  tau_batter ~ normal(0, 5);      // half-normal via <lower=0>
  z_batter   ~ normal(0, 1);

  sigma      ~ normal(0, 8);      // half-normal via <lower=0>

  // likelihood (grouped normal with sd scaled by 1/sqrt(n))
  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    real mu  = alpha
             + b_batter[batter_idx[n]]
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
              + beta_t    * season_t[n]
              + beta_age1 * age_c[n]
              + beta_age2 * age_c2[n]
              + lvl;
  }
}