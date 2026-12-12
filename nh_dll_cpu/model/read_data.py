import ctypes
import numpy as np
import pandas as pd
import os

def read_camels_data(file_path, start_date="1988-10-01", end_date="1999-09-30"):
    """
    Reads CAMELS forcing data, filters by date range, and returns selected columns.

    Parameters
    ----------
    file_path : str
        Path to the CAMELS forcing file.
    start_date : str or pd.Timestamp, optional
        Start date for filtering (default: "1989-10-01").
    end_date : str or pd.Timestamp, optional
        End date for filtering (default: "1999-09-30").

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with selected columns:
        ['prcp(mm/day)', 'srad(W/m2)', 'tmax(C)', 'tmin(C)', 'vp(Pa)']
    """
    # Read raw file
    df = pd.read_csv(file_path, skiprows=3, delim_whitespace=True)

    # Construct datetime column
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))

    # Filter by date range
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df_filtered = df[(df["date"] >= start) & (df["date"] <= end)]

    # Drop date column and reset index
    df_filtered = df_filtered.set_index('date')

    # Select final columns
    df_final = df_filtered[['prcp(mm/day)', 'srad(W/m2)', 'tmax(C)', 'tmin(C)', 'vp(Pa)']]

    df_final = (df_final - df_final.mean()) / df_final.std()

    return df_final

def create_windows(df, seq_length=365):
    data = df.values.astype(np.float32)
    n = len(data)

    windows = []
    for i in range(n - seq_length + 1):
        windows.append(data[i:i+seq_length])

    return np.stack(windows)

def read_usgs_streamflow(
    file_path,
    start_date="1989-10-01",
    end_date="1999-09-30",
    convert_to_mm_day=True
):
    """
    Reads USGS streamflow data, filters by date range, and converts units.

    Parameters
    ----------
    file_path : str
        Path to the CAMELS streamflow file.
    start_date : str or pd.Timestamp, optional
        Start date for filtering (default: "1989-10-01").
    end_date : str or pd.Timestamp, optional
        End date for filtering (default: "1999-09-30").

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with columns:
        ['Basin', 'Year', 'Mnth', 'Day', 'Streamflow'] and index as datetime.
    """
    # Read raw file
    df = pd.read_csv(file_path, delim_whitespace=True, header=None)

    # Rename columns
    df.rename(
        columns={0: "Basin", 1: "Year", 2: "Mnth", 3: "Day", 4: "Streamflow"},
        inplace=True
    )

    # Construct datetime column
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))

    # Filter by date range
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df_filtered = df[(df["date"] >= start) & (df["date"] <= end)]

    # Convert units from cfs to mm/day
    df_filtered["Streamflow"] = (df_filtered["Streamflow"] * 2.4466) / 336.78

    # Set datetime index
    df_filtered = df_filtered.set_index("date")

    return df_filtered
