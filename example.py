"""A small tour of what py2c can compile."""


class Shape:
    def __init__(self, name):
        self.name = name

    def area(self):
        raise NotImplementedError

    def __str__(self):
        return f"{self.name}: area {self.area():.2f}"


class Circle(Shape):
    def __init__(self, r):
        super().__init__("circle")
        self.r = r

    def area(self):
        return 3.14159 * self.r ** 2


class Rect(Shape):
    def __init__(self, w, h):
        super().__init__("rectangle")
        self.w, self.h = w, h

    def area(self):
        return self.w * self.h


def primes():
    """An endless generator."""
    found = []
    n = 2
    while True:
        if all(n % p for p in found):
            found.append(n)
            yield n
        n += 1


for shape in sorted([Circle(2), Rect(3, 4), Rect(1, 1)], key=lambda s: s.area()):
    print(shape)

print("primes:", [p for p, _ in zip(primes(), range(10))])

counts = {}
for word in "the cat and the dog and the bird".split():
    counts[word] = counts.get(word, 0) + 1
print("words:", counts)

try:
    print(10 // 0)
except ZeroDivisionError as e:
    print("caught:", e)
