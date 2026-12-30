def find_primes(n):
    primes = []
    p = True
    for num in range(2,n):
        if n%num == 0:
            p = False   
    return p 
    #print(f'{n} is Prime? {p}')

print('primes?')
for i in range(2,40):
    if find_primes(i):
        print(f'{i} is PRIME')
