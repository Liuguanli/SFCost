from abc import ABC, abstractmethod

class Ordering(ABC):
    """
    Base class representing a general ordering system.
    Attributes:
        bit_num (int): Number of bits used for encoding.
        dim (int): Dimensionality of the space.
        is_rank_space (bool): Indicates whether the ordering is rank-based.
    """
    def __init__(self, bit_num: int, dim: int, is_rank_space: bool):
        self.bit_num = bit_num
        self.dim = dim
        self.is_rank_space = is_rank_space

    def describe(self):
        """
        Returns a string description of the ordering.
        """
        return f"{self.__class__.__name__}: bit_num={self.bit_num}, dim={self.dim}, is_rank_space={self.is_rank_space}"

    @abstractmethod
    def transform(self, point):
        """
        Abstract method to apply the space-filling curve transformation.
        Subclasses must implement this method.
        :param point: The input point (tuple) in space.
        :return: A transformed representation.
        """
        pass


class HCOrdering(Ordering):
    """
    Hilbert Curve Ordering.
    """
    def __init__(self, bit_num: int, dim: int, is_rank_space: bool):
        super().__init__(bit_num, dim, is_rank_space)

        self.M = 1 << (self.bit_num - 1)  # Highest bit mask
        self.mask = (1 << self.bit_num) - 1  # Mask for extracting bit_num bits
    
    def transform(self, point):
        """
        Applies Hilbert Curve transformation to a given point (bit-represented).
        :param point: A tuple of bit strings, each representing a coordinate.
        :return: The Hilbert index as an integer.
        """
        num_bits = len(point[0])  # Get bit length (assuming all bit strings are same length)

        # Convert tuple of bit strings into a list of bit lists
        x = [list(bits) for bits in point]

        index = 0  # Final Hilbert index

        # Initial transformation
        t = ["0"] * num_bits
        for i in range(self.dim - 1, -1, -1):
            if x[i][0] == "1":
                t[0] = "1"

        for i in range(self.dim):
            x[i] = [str(int(x[i][j]) ^ int(t[j])) for j in range(num_bits)]

        # Hilbert index calculation
        for i in range(num_bits):
            s = self.dim - 1
            for j in range(self.dim - 1, -1, -1):
                index = (index << 1) | int(x[j][i])
                if x[j][i] == "1":
                    s ^= j
            for j in range(self.dim):
                if x[j][i] == "1":
                    x[j] = [str(int(x[j][k]) ^ 1) for k in range(num_bits)]

        return index

class ZCOrdering(Ordering):
    """
    Z-Curve Ordering.
    """
    def __init__(self, bit_num: int, dim: int, is_rank_space: bool):
        super().__init__(bit_num, dim, is_rank_space)

    def transform(self, point):
        """
        Applies Z-Curve transformation to a given point.
        :param point: The input point (tuple) in space.
        :return: A transformed representation.
        """
        interleaved_bits = ''.join(''.join(bits[i] for bits in point) for i in range(self.bit_num))
        
        # Convert back to integer
        return int(interleaved_bits, 2)


class LCOrdering(Ordering):
    """
    Lebesgue Curve (Morton Order) Ordering.
    """
    def __init__(self, bit_num: int, dim: int, is_rank_space: bool):
        super().__init__(bit_num, dim, is_rank_space)

    def transform(self, point):
        """
        Applies Lebesgue Curve transformation to a given point.
        :param point: The input point (tuple) in space.
        :return: A transformed representation.
        """
        concatenated_bits = ''.join(point)
        
        # Convert concatenated binary string to an integer
        return int(concatenated_bits, 2)

def create_ordering(order_type: str, bit_num: int, dim: int, is_rank_space: bool):
    """
    Factory function to create an Ordering object based on the given type.
    
    :param order_type: Type of ordering ('hc' for Hilbert Curve, 'zc' for Z-Curve, 'lc' for Lebesgue Curve).
    :param bit_num: Number of bits used for encoding.
    :param dim: Dimensionality of the space.
    :param is_rank_space: Indicates whether the ordering is rank-based.
    :return: An instance of the specified Ordering subclass.
    """
    order_type = order_type.lower()
    if order_type == "hc":
        return HCOrdering(bit_num, dim, is_rank_space)
    elif order_type == "zc":
        return ZCOrdering(bit_num, dim, is_rank_space)
    elif order_type == "lc":
        return LCOrdering(bit_num, dim, is_rank_space)
    else:
        raise ValueError(f"Unknown ordering type: {order_type}")

# Testing the classes
# hc = create_ordering("HC", 4, 2, True)
# zc = create_ordering("ZC", 4, 3, False)
# lc = create_ordering("LC", 8, 2, True)

# print(hc.describe())
# print(hc.transform((1, 2)))

# print(zc.describe())
# print(zc.transform((3, 4, 5)))

# print(lc.describe())
# print(lc.transform((5, 6)))
