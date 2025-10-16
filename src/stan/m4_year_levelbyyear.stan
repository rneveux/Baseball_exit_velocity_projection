// m4_year_levelbyyear.stan
data {
  int<lower=1> N;
  vector[N] ybar;
  vector<lower=0>[N] inv_sqrt_n;

  vector[N] season_t;
  vector[N] age_c;
  vector[N] age_c2;

  int<lower=1> B;
  array[N] int<lower=1, upper=B> batter_idx;

  int<lower=1> L;                        // 1 = MLB baseline
  array[N] int<lower=1, upper=L> level_id;

  int<lower=1> Y;                        // training years
  array[N] int<lower=1, upper=Y> year_idx;
}

parameters {
  real alpha;
  real beta_t;
  real beta_age1;
  real beta_age2;

  // global offsets per non-MLB level, plus year deviations
  vector[L-1] delta_level;               // base offsets vs MLB
  matrix[L-1, Y] z_lev_year;             // standard normals
  vector<lower=0>[L-1] tau_lev;          // sd per level for year deviations

  // random effects (non-centered)
  vector[B] z_batter;
  real<lower=0> tau_batter;

  vector[Y] z_year;
  real<lower=0> tau_year;

  real<lower=1e-6> sigma;
}

transformed parameters {
  vector[B] b_batter = tau_batter * z_batter;
  vector[Y] u_year   = tau_year   * z_year;

  // level-by-year deviations (row-wise scaling)
  matrix[L-1, Y] u_lev_year = diag_pre_multiply(tau_lev, z_lev_year);
}

model {
  // priors
  alpha        ~ normal(89, 5);
  beta_t       ~ normal(0, 1);
  beta_age1    ~ normal(0, 1);
  beta_age2    ~ normal(0, 1);

  delta_level  ~ normal(0, 1);
  to_vector(z_lev_year) ~ normal(0, 1);
  tau_lev      ~ normal(0, 1);           // half-normal via <lower=0>

  tau_batter   ~ normal(0, 5);  z_batter ~ normal(0, 1);
  tau_year     ~ normal(0, 2);  z_year   ~ normal(0, 1);

  sigma        ~ normal(0, 8);

  for (n in 1:N) {
    real lvl = 0;
    if (level_id[n] > 1) {
      int li = level_id[n] - 1;          // map 2..L -> 1..(L-1)
      lvl = delta_level[li] + u_lev_year[li, year_idx[n]];
    }
    real mu  = alpha
             + b_batter[batter_idx[n]]
             + u_year[year_idx[n]]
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
    real lvl = 0;
    if (level_id[n] > 1) {
      int li = level_id[n] - 1;
      lvl = delta_level[li] + u_lev_year[li, year_idx[n]];
    }
    mu_hat[n] = alpha
              + b_batter[batter_idx[n]]
              + u_year[year_idx[n]]
              + beta_t    * season_t[n]
              + beta_age1 * age_c[n]
              + beta_age2 * age_c2[n]
              + lvl;
  }
}