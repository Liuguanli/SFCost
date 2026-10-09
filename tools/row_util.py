import struct
import decimal
import datetime

def convert_value(value, target_type):
    """Convert value to the specified target type."""
    try:
        if target_type == datetime.date:
            return datetime.datetime.strptime(value, "%Y-%m-%d").date()
        elif target_type == datetime.datetime:
            fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in value else "%Y-%m-%d %H:%M:%S"
            return datetime.datetime.strptime(value, fmt)        
        val = target_type(value) 
        return val
    except ValueError as e:
        raise ValueError(f"Failed to convert {value} to {target_type}: {e} fmt: {fmt}")
    except TypeError as e:
        raise TypeError(f"Failed to convert {value} to {target_type}: {e} fmt: {fmt}")
    

# def convert_value(value, target_type):
#     """Convert value to the specified target type, ensuring correct parsing."""
#     if value is None or value == "":  # 处理 None 或 空字符串
#         return None

#     if isinstance(value, str):
#         value = value.strip("'\"")  # 去掉可能的引号

#     try:
#         if target_type == datetime.date:
#             return datetime.datetime.strptime(value, "%Y-%m-%d").date()
#         elif target_type == datetime.datetime:
#             return datetime.datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
#         elif target_type == int:
#             return int(value)  # 确保转换为整数
#         elif target_type == float:
#             return float(value)  # 确保转换为浮点数
#     except ValueError as e:
#         raise ValueError(f"Failed to convert {value} to {target_type}: {e}")

#     return target_type(value)

def map_column_value_to_unsigned(value, n_bits=64):
    """Convert various data types to an unsigned n-bit integer while preserving order."""
    if value is None:
        return (1 << n_bits) - 1  # Max unsigned value

    if isinstance(value, int):
        return value & ((1 << n_bits) - 1)  # Ensure unsigned int

    elif isinstance(value, float):
        bits = struct.unpack('Q', struct.pack('d', value))[0]  # Convert float to IEEE 754
        return bits & ((1 << n_bits) - 1)  # Ensure within n-bit range

    elif isinstance(value, str):
        return convert_string_to_unsigned(value.strip("'\""), n_bits)  # Remove extra quotes

    elif isinstance(value, datetime.date):  
        # Convert date to datetime (set time to midnight)
        dt_value = datetime.datetime(value.year, value.month, value.day)
        return int(dt_value.timestamp() * 1000) & ((1 << n_bits) - 1)  # Convert to milliseconds

    elif isinstance(value, datetime.datetime):  
        return int(value.timestamp() * 1000) & ((1 << n_bits) - 1)  # Convert to milliseconds

    elif isinstance(value, bytes):
        return int.from_bytes(value, byteorder='big', signed=False) & ((1 << n_bits) - 1)

    elif isinstance(value, decimal.Decimal):
        return int(value) & ((1 << n_bits) - 1)  # Convert decimal to int

    elif isinstance(value, bool):
        return (1 << n_bits) - 1 if value else 0  # True -> Max unsigned, False -> 0

    raise TypeError(f"Unsupported data type: {type(value)}")

def int_to_unsigned(value, n_bits):
    """Convert signed integer to an n-bit unsigned integer using linear mapping."""
    min_val = - (1 << (n_bits - 1))  # -2^(n-1)
    max_val = (1 << (n_bits - 1)) - 1  # 2^(n-1) - 1
    range_val = max_val - min_val

    # Scale value to unsigned range
    unsigned_value = ((value - min_val) * ((1 << n_bits) - 1)) // range_val
    return unsigned_value & ((1 << n_bits) - 1)


def convert_string_to_unsigned(s, n_bits):
    """Convert a string into an n-bit unsigned integer representation (up to n_bits/8 characters)."""
    result = 0
    length = min(len(s), n_bits // 8)  # Only consider first n_bits/8 characters
    for i in range(length):
        result = (result << 8) | (ord(s[i]) & 0xFF)
    return result & ((1 << n_bits) - 1)  # Ensure unsigned


def convert_bytes_to_unsigned(b, n_bits):
    """Convert a byte array to an unsigned n-bit integer."""
    b = b[: n_bits // 8].ljust(n_bits // 8, b'\x00')  # Pad or truncate
    return int.from_bytes(b, byteorder='big', signed=False)


def to_n_bit_binary(value, n):
    """Convert an integer to an `n`-bit binary string representation."""
    return format(value & ((1 << n) - 1), f'0{n}b')


def test():
    values = [
        124,
        123,
        -123,
        -124,
        46,  # 负数应转换为无符号
        45,  # 负数应转换为无符号
        -45,  # 负数应转换为无符号
        -46,  # 负数应转换为无符号
        46.67,  # Float → IEEE 754
        45.67,  # Float → IEEE 754
        -45.67,  # Float → IEEE 754
        -46.67,  # Float → IEEE 754
        "Hello",
        datetime.datetime(2025, 3, 21, 12, 0, 0),
        datetime.datetime(2025, 3, 21, 11, 0, 0),
        datetime.datetime(2025, 3, 20, 12, 0, 0),
        b'\x01\x02\x03\x04',
        True,
        decimal.Decimal("12345.67")
    ]

    bit_lengths = [8, 16, 32, 64]  # 需要转换的比特位长度

    for v in values:
        print(f"\nValue: {v}")
        for n in bit_lengths:
            unsigned_value = map_column_value_to_unsigned(v, n)
            print(f"{n}-bit Unsigned: {unsigned_value}, Binary: {to_n_bit_binary(unsigned_value, n)}")



# **测试案例**
if __name__ == "__main__":
    test()