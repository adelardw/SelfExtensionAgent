"""Evaluation-only checks, loaded after selection."""

TESTS = {
    "hypot": "all(unit(x,y)**2<=x*x+y*y<(unit(x,y)+1)**2 and unit(x,y)>=0 for x,y in [(0,0),(-3,4),(10**401,7)])",
    "diagonal": "all(unit(x,y)**2<=x*x-y*y<(unit(x,y)+1)**2 and unit(x,y)>=0 for x,y in [(0,0),(7,7),(10**400,10**399)])",
    "bins": "all(unit(x,y)**2<=x+y<(unit(x,y)+1)**2 and unit(x,y)>=0 for x,y in [(0,0),(5,4),(10**420,9)])",
    "canvas": "unit(0,4)==0 and all((unit(x,y)-1)**2<x*y<=unit(x,y)**2 for x,y in [(5,5),(2,7),(10**400+1,9)])",
    "margin": "unit(0,0)==2 and all((unit(x,y)-3)**2<x+y<=(unit(x,y)-2)**2 for x,y in [(4,5),(10**401,1)])",
    "surplus": "all(unit(x,y)==v for x,y,v in [(0,0,0),(8,1,0),(3,2,4),(10**400,1,2*10**200)])",
    "pack": "all(unit(x,y)==-((-3*x)//y) for x in (0,11,10**402+1) for y in (1,3,7))",
    "align": "all(unit(x,y)==-((-x)//y)*y for x in (-10**390-1,-31,0,9,10**400+1) for y in (1,2,7))",
    "charge": "all(unit(x,y)==-7*((5-x)//y) for x in (5,8,10**410+1) for y in (1,3,11))",
    "leading": "all(unit(v,0) is bool(v and v[0] in '0123456789') for v in ('','0','9z','x','²','８','a2'))",
    "positions": "unit('A1１２B3²',0)==[1,5] and unit('',0)==[] and unit('097',0)==[0,1,2]",
    "strip": "unit('2a²9４',0)=='a²４' and unit('',0)=='' and unit('id0',0)=='id'",
    "decimal": "unit('٢2',0) is True and unit('²',0) is False and unit('',0) is False",
    "floor": "all(unit(a,b)==a//b for a in (-2**97-1,17,10**421-1) for b in (2,7))",
    "nearest": "all(unit(a,b)==round(a/b) for a in range(50) for b in range(1,10)) and unit(2**89+3,2)==2**88+2",
    "unique": "unit([7,3,8,3,7,5],0)==[7,3,8,5] and unit([],0)==[]",
}
