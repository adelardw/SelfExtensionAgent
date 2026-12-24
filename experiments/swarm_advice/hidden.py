"""Only imported after selection has been frozen."""

TESTS = {
    "pages": "all(unit(x,y)==((x+y-1)//y,(x-1)%y+1 if x else 0) for x in (0,1,6,2**80+1,10**410) for y in (1,2,3,20))",
    "power": "all(unit(b**p+i,b)==p+(i>0) for b in (2,3,11) for p in (4,91,421) for i in (-1,0,1)) and unit(1,9)==0",
    "radius": "all(unit(x,y)==k for x,y,k in [(0,0,0),(-8,15,17),(2**79,1,2**79+1),(10**380,0,10**380)])",
    "triangle": "all(unit(b*n*(n+1)//2+i,b)==n-(i<0) for n in (3,2**80,10**210) for b in (1,7) for i in (-1,0,1)) and unit(0,4)==0",
    "discount": "all(unit(a,b)==(a*(10000-b)+4999)//10000 for a in (1,33,2**81+1,10**400+7) for b in (0,1,2500,5000,10000))",
    "grid": "all(unit(a,b)==((2*a+b)//(2*b))*b for a in (-2**80-1,-9,-1,0,8,2**85+1,10**401+3) for b in (1,2,3,7))",
    "harmonic": "all(unit(a,b)==2*a*b//(a+b) for a in (1,9,2**80-1,10**401) for b in (5,2**80+1,10**400))",
    "scaled": "all(unit(11*k+i,30*k)==expected for k in (1,2**75,10**420) for i,expected in ((-1,1),(0,0),(1,2))) and unit(-1,1)==1",
    "center": "unit(iter([]),0)==[] and unit(iter([1,1]),0)==[] and unit(iter([-5,1,3,-4,1]),0)==[1,3,1]",
    "trim": "unit(iter([]),0)==[] and unit(iter([1,1]),0)==[] and unit(iter([2,1,-1,1,3]),0)==[2,1,1]",
    "rare": "unit(iter([]),3)==[] and unit(iter([2,7,3,3,7,2,2]),2)==[7,3] and unit(iter([0,-1,2,2]),1)==[0,-1]",
    "suffix": "unit(iter([]),0)==[] and unit(iter([5]),0)==[0] and unit(iter([-2,3,0,-1]),0)==[2,-1,-1,0]",
    "rebalance": "unit(iter([]),0)==-1 and unit(iter([7]),0)==0 and unit(iter([0,0]),0)==0 and unit(iter([1,-1,4,0]),0)==2",
    "top": "unit(iter([3,2,1]),0)==[] and unit(iter([]),3)==[] and unit(iter([-1,1,-1,1]),5)==[-1,1,-1,1]",
    "wrap": "unit('',4)=='' and unit('word',13)=='ordw' and unit('cat',-8)=='atc'",
    "mask": "unit('a1٢3b','!')=='a!٢!b' and unit('4x9','.')=='.x.' and unit('x7','')=='x'",
    "merge": "unit([],[])==[] and unit([1,1,2,4],[1,2,2,2,3])==[1,1,2,2,2,3,4]",
    "split": "unit([],1)==[[]] and unit([4,3],0)==[[4,3]] and unit([1,1],1)==[[],[],[]]",
}
