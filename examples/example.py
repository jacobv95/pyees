from pyees import sheetsFromFile

dat1 = sheetsFromFile('example1.xlsx', 'A-B', 'C-D')
q1 = dat1.A + dat1.B
print(q1)

dat2 = sheetsFromFile('example2.xlsx', 'A-B', 'C-D')
q2 = dat2.A + dat2.B
print(q2)
