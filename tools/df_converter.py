import pandas as pd
import numpy as np


def string_to_int32(s, num_chars=4):
    """
    Convert a string to an int32 value:
    - Take the first `num_chars` characters (pad if necessary)
    - Compute UTF-8 encoded integer values
    - Combine them into a 32-bit integer
    """
    if not isinstance(s, str) or not s:
        return 0  # Return 0 for empty or non-string values
    
    # Take the first `num_chars` characters (pad with spaces if too short)
    s = s[:num_chars].ljust(num_chars)
    
    # Compute UTF-8 encoded integer values
    encoded_values = [ord(c) for c in s]  # Get Unicode codes
    result = sum(v * (256 ** i) for i, v in enumerate(encoded_values))  # Base-256 combination

    return result

def convert_to_int32(df, float_precision=6, str_length=4):
    """
    Convert all columns in a DataFrame to int32:
    - Boolean: Convert `True` to 1, `False` to 0
    - Float: Preserve `float_precision` decimal places before conversion
    - String/Object: Convert to int64 using UTF-8 encoding
    - Datetime: Convert to Unix timestamp (seconds)
    - Timedelta: Convert to integer seconds
    - Category: Convert to integer codes
    - Integer: Ensure int32 type
    """
    df_converted = df.copy()
    scale_factor = 10 ** float_precision
    
    for col in df_converted.columns:
        dtype = df_converted[col].dtype
        
        # Handle boolean type (True -> 1, False -> 0)
        if dtype == bool or np.issubdtype(dtype, np.bool_):
            df_converted[col] = df_converted[col].astype('int32')

        # Handle float type (preserve precision)
        elif pd.api.types.is_float_dtype(dtype):
            df_converted[col] = df_converted[col].fillna(0) * scale_factor
            df_converted[col] = df_converted[col].astype('int32')
          
        # Handle string and object type (convert using encoding)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            df_converted[col] = df_converted[col].astype(str).apply(lambda x: string_to_int32(x, str_length)).astype('int32')

        # Handle datetime type (convert to Unix timestamp)
        elif np.issubdtype(dtype, np.datetime64):
            df_converted[col] = df_converted[col].astype('int32') // 10**9  # Convert to seconds

        # Handle timedelta type (convert to integer seconds)
        elif np.issubdtype(dtype, np.timedelta64):
            df_converted[col] = df_converted[col].astype('int32')

        # Handle category type (convert to integer codes)
        elif dtype.name == 'category':
            df_converted[col] = df_converted[col].cat.codes.astype('int32')

        # Handle integer type (ensure int32)
        elif np.issubdtype(dtype, np.integer):
            df_converted[col] = df_converted[col].astype('int32')

        # Handle other unknown types (force conversion)
        else:
            df_converted[col] = pd.to_numeric(df_converted[col], errors='coerce').fillna(0).astype('int32')

    return df_converted


def string_to_int64(s, num_chars=8):
    """
    Convert a string to an int64 value:
    - Take the first `num_chars` characters (pad if necessary)
    - Compute UTF-8 encoded integer values
    - Combine them into a 64-bit integer
    """
    if not isinstance(s, str) or not s:
        return 0  # Return 0 for empty or non-string values
    
    # Take the first `num_chars` characters (pad with spaces if too short)
    s = s[:num_chars].ljust(num_chars)
    
    # Compute UTF-8 encoded integer values
    encoded_values = [ord(c) for c in s]  # Get Unicode codes
    result = sum(v * (256 ** i) for i, v in enumerate(encoded_values))  # Base-256 combination

    return result


def convert_to_int64(df, float_precision=6, str_length=8):
    """
    Convert all columns in a DataFrame to int64:
    - Boolean: Convert `True` to 1, `False` to 0
    - Float: Preserve `float_precision` decimal places before conversion
    - String/Object: Convert to int64 using UTF-8 encoding
    - Datetime: Convert to Unix timestamp (seconds)
    - Timedelta: Convert to integer seconds
    - Category: Convert to integer codes
    - Integer: Ensure int64 type
    """
    df_converted = df.copy()
    scale_factor = 10 ** float_precision
    
    for col in df_converted.columns:
        dtype = df_converted[col].dtype
        
        # Handle boolean type (True -> 1, False -> 0)
        if dtype == bool or np.issubdtype(dtype, np.bool_):
            df_converted[col] = df_converted[col].astype('int64')

        # Handle float type (preserve precision)
        elif pd.api.types.is_float_dtype(dtype):
            df_converted[col] = df_converted[col].fillna(0) * scale_factor
            df_converted[col] = df_converted[col].astype('int64')
          
        # Handle string and object type (convert using encoding)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            df_converted[col] = df_converted[col].astype(str).apply(lambda x: string_to_int64(x, str_length)).astype('int64')

        # Handle datetime type (convert to Unix timestamp)
        elif np.issubdtype(dtype, np.datetime64):
            df_converted[col] = df_converted[col].astype('int64') // 10**9  # Convert to seconds

        # Handle timedelta type (convert to integer seconds)
        elif np.issubdtype(dtype, np.timedelta64):
            df_converted[col] = df_converted[col].astype('int64')

        # Handle category type (convert to integer codes)
        elif dtype.name == 'category':
            df_converted[col] = df_converted[col].cat.codes.astype('int64')

        # Handle integer type (ensure int64)
        elif np.issubdtype(dtype, np.integer):
            df_converted[col] = df_converted[col].astype('int64')

        # Handle other unknown types (force conversion)
        else:
            df_converted[col] = pd.to_numeric(df_converted[col], errors='coerce').fillna(0).astype('int64')

    return df_converted


# df = pd.DataFrame({
#     "int_column": [1, 2, 3],
#     "float_column": [1.1, 2.5, -3.9],
#     "bool_column": [True, False, True],
#     "str_column": ["4", "5", "six"],
#     "datetime_column": pd.to_datetime(["2022-01-01", "2023-01-01", "2024-01-01"]),
#     "timedelta_column": pd.to_timedelta(["1 days", "2 days", "3 days"])
#     # "category_column": pd.Categorical(["A", "B", "A"])
# })

# df_converted = convert_to_int64(df)

# print(df_converted.head())

