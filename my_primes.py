def find_primes(n):
    primes = []
    p = True
    for num in range(2,n):
        if n%num == 0:
            p = False   
    print(f'{n} is Prime? {p}')
    return p

print('primes?')
for i in range(2,40):
    find_primes(i)
