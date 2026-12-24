# goal, public assertion, independent held-out assertion. No hidden examples in prompts.
CASES = {
    "ceil": (
        "Return ceil(a / b) for any signed integer a and positive integer b.",
        "unit(2**75+1,2)==2**74+1 and unit(-7,2)==-3",
        "all(unit(a,b)==-((-a)//b) for a in range(-19,20) for b in range(1,9)) and unit(-10**400,10)==-10**399",
    ),
    "percent": (
        "Return integer percent a/b rounded to nearest, ties UP. Integers 0<=a<=b, b>0.",
        "unit(1,8)==13 and unit(2**80-1,2**83)==12",
        "all(unit(a,b)==(200*a+b)//(2*b) for b in range(1,80) for a in range(b+1))",
    ),
    "ratio": (
        "Given signed integer pairs (numerator, positive denominator) a,b, return -1 if a/b as two rational values compare less, 0 if equal, else 1. Compare a versus b.",
        "unit((2**64+1,2**64),(1,1))==1 and unit((-2,4),(-1,2))==0",
        "all(unit((a,b),(c,d))==((a*d>c*b)-(a*d<c*b)) for a in range(-5,6) for b in range(1,6) for c in range(-4,5) for d in range(1,5))",
    ),
    "buckets": (
        "Return smallest positive integer k such that k*k*b >= a. Integer a>=0, b>0.",
        "unit(2**160+1,1)==2**80+1 and unit(0,7)==1",
        "all((unit(a,b)-1)**2*b<a<=unit(a,b)**2*b for a in range(1,150) for b in range(1,11)) and unit(10**400,1)==10**200",
    ),
    "tie": (
        "Return nearest integer to a/b, exact ties to EVEN. Signed integer a and positive integer b.",
        "unit(2**80+3,2)==2**79+2 and unit(-5,2)==-2",
        "all(unit(a,b)==round(a/b) for a in range(-99,100) for b in range(1,16)) and unit(-(2**91+1),2)==-2**90",
    ),
    "digits": (
        "Return the number of digits of nonnegative integer a in integer base b>=2. Zero has one digit.",
        "unit(10**70-1,10)==70 and unit(0,2)==1",
        "all(unit(b**p-1,b)==p and unit(b**p,b)==p+1 for b in range(2,15) for p in (1,2,7,90,500))",
    ),
    "geomean": (
        "Return floor of the geometric mean of two nonnegative integers a,b.",
        "unit(2**120-1,2**120+1)==2**120-1 and unit(2,3)==2",
        "all(unit(a,b)**2<=a*b<(unit(a,b)+1)**2 for a in range(25) for b in range(25)) and unit(10**501,10**501)==10**501",
    ),
    "div": (
        "Return a/b truncated towards zero. Signed integer a and nonzero signed integer b.",
        "unit(-(2**80+3),2)==-(2**79+1) and unit(5,-2)==-2",
        "all(unit(a,b)==int(a/b) for a in range(-55,56) for b in range(-10,11) if b) and unit(-10**400,-10)==10**399",
    ),
}
