import pandas as pd

def make_time_splits(
    df,
    *,
    start_val_year = 2020,   # 1st test year
    end_val_year = 2023      # last test year
):
    """
    Create time-based folds:
      - Train = rows with season <= Y
      - Test  = rows with season == Y+1
    for each Y+1 in [start_val_year, end_val_year].

    Returns
    -------
    dict[int, tuple[pd.DataFrame, pd.DataFrame]]
        {val_year: (train_df, test_df)}
    """
    if "season" not in df.columns:
        raise ValueError("Expected a 'season' column in the dataframe.")

    df = df.copy()

    splits = {}
    for val_year in range(start_val_year, end_val_year + 1):
        Y = val_year - 1
        train_df = df[df["season"] <= Y].copy()
        test_df  = df[df["season"] == val_year].copy()
        splits[val_year] = (train_df.reset_index(drop=True), test_df.reset_index(drop=True))
    return splits

def make_train_all_and_external_test(
    train_df,
    external_test_df,
    *,
    test_season = None,
):
    """
    Return (train_df_all_years, test_df_external) where:
      - train_df_all_years == all rows from the training file
      - test_df_external == the external test file

    This function performs no modeling and no filtering—only prepares the two frames.
    For final prediction.
    """
    if "season" not in train_df.columns:
        raise ValueError("Training dataframe must contain a 'season' column.")

    tr = train_df.copy()
    te = external_test_df.copy()

    return (tr.reset_index(drop=True), te.reset_index(drop=True))
