TESTS = {
    "offset": "all(unit(x,y)==(x-1)//y for x in (-10**380,0,2**101,9) for y in (1,2,7))",
    "labels": "unit('A09٣９',0)==2 and unit('',0)==0",
    "batch": "all(unit(x,y)==1-((-x)//y) for x in (0,9,10**399) for y in (1,2,3))",
    "fields": "unit(['','a','³','٣','3','１２'],0)==['٣','3','１２']",
}
