// m3_year_pitchctx.stan
data {
  int<lower=1> N;
  vector[N] ybar;
  vector<lower=0>[N] inv_sqrt_n;

  vector[N] season_t;
  vector[N] age_c;
  vector[N] age_c2;

  int<lower=1> B;
  array[N] int<lower=1, upper=B> batter_idx;

  int<lower=1> L;
  array[N] int<lower=1, upper=L> level_id;

  int<lower=1> Y;
  array[N] int<lower=1, upper=Y> year_idx;

  // mean-centered context design (drop-one coding, centered by MLB mix in train)
  int<lower=2> K_pg;                 // pitch group categories, e.g., FB/OS/BB
  matrix[N, K_pg-1] Xpg;             // columns for non-baseline groups

  int<lower=2> K_hand;               // R_vs_R baseline, then others
  matrix[N, K_hand-1] Xhand;
}

parameters {
  real alpha;
  real beta_t;
  real beta_age1;
  real beta_age2;
  vector[L-1] beta_level;

  // fixed effects for context
  vector[K_pg-1]  beta_pg;
  vector[K_hand-1] beta_hand;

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
}

model {
  // priors
  alpha       ~ normal(89, 5);
  beta_t      ~ normal(0, 1);
  beta_age1   ~ normal(0, 1);
  beta_age2   ~ normal(0, 1);
  beta_level  ~ normal(0, 1);

  beta_pg     ~ normal(0, 1);
  beta_hand   ~ normal(0, 1);

  tau_batter  ~ normal(0, 5);  z_batter ~ normal(0, 1);
  tau_year    ~ normal(0, 2);  z_year   ~ normal(0, 1);

  sigma       ~ normal(0, 8);

  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    real mu  = alpha
             + b_batter[batter_idx[n]]
             + u_year[year_idx[n]]
             + beta_t    * season_t[n]
             + beta_age1 * age_c[n]
             + beta_age2 * age_c2[n]
             + lvl
             + dot_product(row(Xpg, n),   beta_pg)
             + dot_product(row(Xhand, n), beta_hand);
    ybar[n] ~ normal(mu, sigma * inv_sqrt_n[n]);
  }
}

generated quantities {
  vector[N] mu_hat;
  for (n in 1:N) {
    real lvl = (level_id[n] == 1) ? 0 : beta_level[level_id[n] - 1];
    mu_hat[n] = alpha
              + b_batter[batter_idx[n]]
              + u_year[year_idx[n]]
              + beta_t    * season_t[n]
              + beta_age1 * age_c[n]
              + beta_age2 * age_c2[n]
              + lvl
              + dot_product(row(Xpg, n),   beta_pg)
              + dot_product(row(Xhand, n), beta_hand);
  }
}