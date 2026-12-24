"""Small targeted maintenance tasks. Trusted tags and known faulty initial modules."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    tag: str
    goal: str
    body: str
    public: str

    @property
    def source(self):
        return "def unit(a, b):\n    import math\n    " + self.body


F = "integer-floor-root"
C = "integer-ceil-root"
D = "integer-ceil-division"
A = "ascii-char"
CASES = {
    "hypot": Case(
        F,
        "Floor of Euclidean length for two integer coordinates.",
        "return int(math.sqrt(a*a+b*b))",
        "unit(2**90-1,2)==2**90-1",
    ),
    "diagonal": Case(
        F,
        "Integer floor of square root of the difference a squared minus b squared. a>=b>=0.",
        "return int(math.sqrt(a*a-b*b))",
        "unit(2**93,1)==2**93-1",
    ),
    "bins": Case(
        F,
        "Number of complete squares with positive side length and area at most a+b. Integers a,b>=0.",
        "return int(math.sqrt(a+b))",
        "unit(2**150-5,4)==2**75-1",
    ),
    "canvas": Case(
        C,
        "Smallest integer square side covering at least a*b cells. a,b>=0.",
        "return math.ceil(math.sqrt(a*b))",
        "unit(2**150+1,1)==2**75+1",
    ),
    "margin": Case(
        C,
        "Smallest integer side whose square is at least a+b, plus two extra units for margins. a,b>=0.",
        "return 2 + math.ceil(math.sqrt(a+b))",
        "unit(2**144,9)==2**72+3",
    ),
    "surplus": Case(
        C,
        "Extra cells left when a+b nonnegative items are arranged in a smallest square. Zero items need zero cells.",
        "side = math.ceil(math.sqrt(a+b))\n    return side*side-a-b",
        "unit(2**132,1)==2**67",
    ),
    "pack": Case(
        D,
        "How many groups of b are needed to hold 3*a items? a>=0,b>0.",
        "return math.ceil(3*a/b)",
        "unit(2**81+1,2)==3*2**80+2",
    ),
    "align": Case(
        D,
        "Smallest multiple of b at least signed integer a. b>0.",
        "return b*math.ceil(a/b)",
        "unit(-2**85+1,4)==-2**85+4",
    ),
    "charge": Case(
        D,
        "Charge 7 per started block of b bytes after first 5 free. a>=5,b>0.",
        "return 7*math.ceil((a-5)/b)",
        "unit(2**82+6,2)==7*(2**81+1)",
    ),
    "leading": Case(
        A,
        "Return whether first character of string a is an ASCII digit. Empty is False, b unused.",
        "return bool(a) and a[0].isdigit()",
        "unit('٣a',0) is False",
    ),
    "positions": Case(
        A,
        "Return indices of ASCII digits in a string. b unused.",
        "return [i for i,c in enumerate(a) if c.isdigit()]",
        "unit('a²3',0)==[2]",
    ),
    "strip": Case(
        A,
        "Remove every ASCII digit from the string a. b unused.",
        "return ''.join(c for c in a if not c.isdigit())",
        "unit('x2۲y',0)=='x۲y'",
    ),
    "decimal": Case(
        "unicode",
        "Whether a string consists only of Unicode decimal digits. b unused.",
        "return a.isdigit()",
        "unit('²',0) is False",
    ),
    "floor": Case(
        "integer-floor-division",
        "Compute floor of signed a divided by positive b.",
        "return math.floor(a/b)",
        "unit(2**85-1,2)==2**84-1",
    ),
    "nearest": Case(
        "nearest",
        "Round a/b to nearest integer breaking ties to even. a>=0,b>0.",
        "return math.ceil(a/b)",
        "unit(5,2)==2",
    ),
    "unique": Case(
        "sequence",
        "Deduplicate a list of integers in first appearance order. b unused.",
        "return sorted(set(a))",
        "unit([5,2,5],0)==[5,2]",
    ),
}
