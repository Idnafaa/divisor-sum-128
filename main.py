import os
import sys
from itertools import compress
from math import gcd, isqrt, prod

# Primes below 30k in chunks, built lazily.  A gcd against a chunk's
# product shows whether any prime in it divides the number, so trial
# division only runs inside chunks that hit.
LIMIT = 30000
CHUNKS = None
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)  # MR, < 2**64


def build_chunks():
    sieve = bytearray(b"\x01") * LIMIT
    sieve[:2] = b"\x00\x00"
    for i in range(2, isqrt(LIMIT) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    primes = list(compress(range(LIMIT), sieve))
    return [
        (prod(primes[i : i + 400]), primes[i : i + 400])
        for i in range(0, len(primes), 400)
    ]


def is_prime(n):
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """A nontrivial factor of composite n, by Pollard-Brent.

    Differences accumulate into one product, a gcd per 128 steps.
    A polynomial whose cycle closes without splitting n is dropped
    for the next constant, so anti-x^2+1 inputs still factor.
    """
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y = 2 + c
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g < n:
            return g
        c += 1


def sigma(n):
    """Sum of all positive divisors of n, from its factorisation."""
    global CHUNKS
    powers = {}
    # (value, may_have_small_factors); children of a stripped
    # remainder skip the chunk gcds.
    stack = [(n, True)]
    while stack:
        m, unstripped = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            powers[m] = powers.get(m, 0) + 1
            continue
        r = isqrt(m)
        if r * r == m:
            stack.append((r, unstripped))
            stack.append((r, unstripped))
            continue
        if unstripped:
            if CHUNKS is None:
                CHUNKS = build_chunks()
            for chunk_product, chunk_primes in CHUNKS:
                if gcd(m, chunk_product) == 1:
                    continue
                for p in chunk_primes:
                    if p * p > m:  # remainder is prime
                        powers[m] = powers.get(m, 0) + 1
                        m = 1
                        break
                    if m % p == 0:
                        e = 0
                        while m % p == 0:
                            m //= p
                            e += 1
                        powers[p] = powers.get(p, 0) + e
                        if m == 1:
                            break
                if m == 1:
                    break
            if m == 1:
                continue
            if m < LIMIT * LIMIT or is_prime(m):
                powers[m] = powers.get(m, 0) + 1
                continue
            r = isqrt(m)
            if r * r == m:
                stack.append((r, False))
                stack.append((r, False))
                continue
        d = rho(m)
        stack.append((d, False))
        stack.append((m // d, False))
    total = 1
    for p, e in powers.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        name = os.listdir(in_dir)[0]
        with open(in_dir + "/" + name, "rb") as fh:
            data = fh.read().split()
        out_path = out_dir + "/" + name.rsplit(".", 1)[0] + ".out"
    except (OSError, IndexError):
        data = sys.stdin.buffer.read().split()
        out_path = None
    if not data:
        return
    cache = {}
    lines = []
    for v in map(int, data[1 : 1 + int(data[0])]):
        if v not in cache:
            cache[v] = sigma(v)
        lines.append(str(cache[v]))
    text = "\n".join(lines) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
