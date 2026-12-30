"""Strict questions. maths/logic: the last line must be exactly 'ANSWER: x'. code: the function is run against hidden tests in a sandbox."""
A = [
 ("What is the sum of all positive integers n < 100 for which n^2 + n is divisible by 12?", str(sum(n for n in range(1, 100) if (n*n + n) % 12 == 0))),
 ("How many 4-digit numbers have digits that are strictly increasing from left to right?", "126"),
 ("A fair die is rolled 3 times. What is the probability that the sum is exactly 10? Give a fraction in lowest terms.", "1/8"),
 ("Find the remainder when 7^2026 is divided by 100.", str(pow(7, 2026, 100))),
 ("How many ways are there to tile a 2 by 10 rectangle with 1 by 2 dominoes?", "89"),
 ("The roots of x^2 - 7x + 5 = 0 are r and s. What is r^3 + s^3?", str(7**3 - 3*5*7)),
 ("How many trailing zeros does 126! have?", str(126//5 + 126//25 + 126//125)),
 ("In a room of 5 people, each person shakes hands with exactly the people whose names start with a different letter. The names are Al, Ann, Bob, Cy, Cat. How many handshakes happen?", "8"),
 ("What is the smallest positive integer with exactly 12 divisors?", "60"),
 ("A clock shows 3:40. What is the smaller angle between the hands, in degrees? Give a number only.", "130"),
 ("Ann, Ben, Cal and Dee run a race with no ties. Ann is neither first nor last. Ben finishes immediately after Cal. Dee finishes before Cal. Who finishes second?", "Ann"),
 ("What does this Python print? x = [1, 2, 3]; y = x; y += [4]; x = x + [5]; print(len(x), len(y))  Give it exactly as printed.", "5 4"),
 ("What does this Python print? print(sum(i*j for i in range(4) for j in range(i)))", str(sum(i*j for i in range(4) for j in range(i)))),
 ("If all bloops are razzies and no razzies are lazzies, can a bloop be a lazzie? Answer yes or no.", "no"),
]
C = [
 ("merge_intervals(intervals): takes a list of [start, end] pairs in any order and returns the merged list sorted by start. Intervals that touch, such as [1,2] and [2,3], merge.", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([])==[]\nassert merge_intervals([[4,5],[1,4]])==[[1,5]]\nassert merge_intervals([[1,10],[2,3]])==[[1,10]]"),
 ("longest_unique(s): returns the length of the longest substring of s without repeated characters.", "assert longest_unique('abcabcbb')==3\nassert longest_unique('')==0\nassert longest_unique('abba')==2\nassert longest_unique('tmmzuxt')==5"),
 ("eval_expr(s): evaluates a string with non-negative integers, + - * /, parentheses and spaces, with normal precedence. Division truncates toward zero. Do not use eval.", "assert eval_expr('2+3*4')==14\nassert eval_expr('(1+(4+5+2)-3)+(6+8)')==23\nassert eval_expr(' 14-3/2 ')==13\nassert eval_expr('2*(5+5*2)/3+(6/2+8)')==21\nassert eval_expr('(1-8)/2')==-3"),
 ("lru(capacity): returns an instance of a class with a method get(k), which returns the value or -1, and a method put(k, v), which evicts the least recently used key when over capacity.", "c=lru(2);c.put(1,1);c.put(2,2)\nassert c.get(1)==1\nc.put(3,3)\nassert c.get(2)==-1\nc.put(4,4)\nassert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4\nc.put(3,9)\nassert c.get(3)==9"),
 ("topo_order(n, edges): returns an order of nodes 0..n-1 such that a comes before b for each edge (a, b), or None if there is a cycle.", "o=topo_order(4,[(0,1),(1,2),(0,3)])\nassert sorted(o)==[0,1,2,3] and o.index(0)<o.index(1)<o.index(2) and o.index(0)<o.index(3)\nassert topo_order(2,[(0,1),(1,0)]) is None\nassert topo_order(1,[])==[0]"),
 ("roman(n): converts an integer from 1 to 3999 to a Roman numeral string.", "assert roman(1994)=='MCMXCIV'\nassert roman(3999)=='MMMCMXCIX'\nassert roman(4)=='IV'\nassert roman(58)=='LVIII'"),
 ("min_coins(coins, amount): returns the fewest coins that sum to amount, with unlimited coins of each kind, or -1 if impossible.", "assert min_coins([1,2,5],11)==3\nassert min_coins([2],3)==-1\nassert min_coins([1],0)==0\nassert min_coins([186,419,83,408],6249)==20"),
 ("parse_csv_line(line): splits one CSV line into fields. Fields can be in double quotes, which can hold commas, and \"\" inside quotes is one quote character. Do not import anything.", "assert parse_csv_line('a,b,c')==['a','b','c']\nassert parse_csv_line('\"a,b\",c')==['a,b','c']\nassert parse_csv_line('\"he said \"\"hi\"\"\",')==['he said \"hi\"','']"),
]
