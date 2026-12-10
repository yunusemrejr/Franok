// Tests for the exact solvers (web/mind/solve.mjs): positive cases per area, Turkish cases, negatives and speed.
import assert from 'node:assert/strict';
import { solve } from '../web/mind/solve.mjs';

const NOW = new Date(2026, 11, 10, 12); // Thursday, 10 December 2026

// [prompt, lang, expected answer, optional text fragment]
const POSITIVE = [
  // arithmetic in words
  ['what is 12 times 7', 'en', '84'],
  ['How much is 15% of 80?', 'en', '12'],
  ['square root of 144', 'en', '12'],
  ['square root of 12', 'en', '2√3', '3.4641'],
  ['2 to the power of 10', 'en', '1024'],
  ['2 to the power of 100', 'en', '1267650600228229401496703205376'],
  ['7 squared', 'en', '49'],
  ['10 factorial', 'en', '3628800'],
  ['half of 50', 'en', '25'],
  ['average of 3, 5 and 10', 'en', '6'],
  ['sum of the numbers from 1 to 100', 'en', '5050'],
  ['what is the sum of the first 10 odd numbers', 'en', '100'],
  ['twelve times seven', 'en', '84'],
  ['what is 100 divided by 8', 'en', '12.5'],
  ['what is 1 divided by 3', 'en', '1/3'],
  ['what is 15 plus 27 minus 3', 'en', '39'],
  ['multiply 6 by 7', 'en', '42'],
  ['what is 20% of 150', 'en', '30'],
  ['20 is what percent of 80', 'en', '25%'],
  ['increase 80 by 15%', 'en', '92'],
  ['cube root of 27', 'en', '3'],
  ['median of 7, 1, 3, 9', 'en', '5'],
  ['product of 6 and 7', 'en', '42'],
  ['18 × 24 + 7', 'en', '439'],
  ['2^10', 'en', '1024'],
  ['sqrt(16) + 3', 'en', '7'],
  ['sin(pi/2)', 'en', '1'],
  ['5!', 'en', '120'],
  ['a third of 90', 'en', '30'],
  ['100\'ün yüzde 15\'i kaç', 'tr', '15'],
  ['12 çarpı 7 kaç eder', 'tr', '84'],
  ['144\'ün karekökü', 'tr', '12'],
  ['7\'nin karesi', 'tr', '49'],
  ['2 üssü 10 kaçtır', 'tr', '1024'],
  ['10 faktöriyel', 'tr', '3628800'],
  ['50\'nin yarısı', 'tr', '25'],
  ['3, 5 ve 10\'un ortalaması', 'tr', '6'],
  ['1\'den 100\'e kadar sayıların toplamı', 'tr', '5050'],
  ['15 artı 27 eksi 3 kaç eder', 'tr', '39'],
  ['10 bölü 4', 'tr', '2,5'],
  ['yüzde 20 si 150', 'tr', '30'],
  // equations
  ['solve 5x + 7 = 42', 'en', 'x = 7'],
  ['x^2 - 7x + 12 = 0', 'en', 'x = 3 or x = 4'],
  ['x² - 7x + 12 = 0', 'en', 'x = 3 or x = 4'],
  ['the positive root of x² = 81', 'en', 'x = 9'],
  ['roots of x^2 - 5x + 6 = 0', 'en', 'x = 2 or x = 3'],
  ['what is x if 3x - 8 = 10', 'en', 'x = 6'],
  ['solve x^2 + x - 1 = 0', 'en', '(−1 − √5)/2'],
  ['solve x^2 + 1 = 0', 'en', 'No real roots'],
  ['solve x^2 - 6x + 9 = 0', 'en', 'double root'],
  ['solve 2x/3 + 1 = 5', 'en', 'x = 6'],
  ['solve x^3 - 6x^2 + 11x - 6 = 0', 'en', 'x = 1 or x = 2 or x = 3'],
  ['the smaller root of x^2 - 9 = 0', 'en', 'x = −3'],
  ['solve x + y = 10 and x - y = 2', 'en', 'x = 6, y = 4'],
  ['solve 2x + 3y = 12, x - y = 1', 'en', 'x = 3, y = 2'],
  ['solve 2x + 1 = 2x + 3', 'en', 'No solution'],
  ['solve 0.5x = 3', 'en', 'x = 6'],
  ['denklemi çöz: 2x + 3 = 11', 'tr', 'x = 4'],
  ['x^2 - 4 = 0 denkleminin pozitif kökü', 'tr', 'x = 2'],
  ['3x - 8 = 10 ise x kaçtır', 'tr', 'x = 6'],
  ['x + y = 10, x - y = 2 denklem sistemini çöz', 'tr', 'x = 6, y = 4'],
  ['x^2 + 1 = 0 denklemini çöz', 'tr', 'Gerçek kök yok'],
  // calculus
  ['derivative of x^3 + 2x', 'en', '3x² + 2', 'The derivative is 3x² + 2.'],
  ['d/dx sin(x)^2', 'en', '2 sin(x) cos(x)'],
  ['derivative of (x^2+1)/(x-1)', 'en', '(x² − 2x − 1)/(x − 1)²'],
  ['derivative of x*e^x', 'en', 'x e^x'],
  ['second derivative of x^4', 'en', '12x²'],
  ['differentiate ln(x)', 'en', '1/x'],
  ["f'(3) for f(x) = x(x+2)", 'en', '8', '8'],
  ["f(x) = x^3, find f'(2)", 'en', '12'],
  ['slope of the tangent to y = x^2 at x = 3', 'en', '6'],
  ['equation of the tangent line to y = x^2 at x = 3', 'en', 'y = 6x − 9'],
  ['derivative of x^2 at x = 5', 'en', '10'],
  ['f(x) = 2x + 1, what is f(3)', 'en', '7'],
  ['integral of x^2 from 0 to 3', 'en', '9'],
  ['integral of 3x^2 + 2x', 'en', 'x³ + x² + C'],
  ['integral of sin(x) from 0 to pi', 'en', '2'],
  ['integral of e^(-x^2) from 0 to 1', 'en', '≈ 0.74682413'],
  ['integrate x^2 from 1 to 2', 'en', '7/3'],
  ['limit of sin(x)/x as x approaches 0', 'en', '1'],
  ['limit of (x^2 - 1)/(x - 1) as x -> 1', 'en', '2'],
  ['lim x->0 (1 - cos(x))/x^2', 'en', '1/2'],
  ['limit of 1/x as x approaches 0', 'en', 'does not exist'],
  ['limit of 1/x^2 as x approaches 0', 'en', '∞'],
  ['limit of (1 + 1/x)^x as x approaches infinity', 'en', 'e'],
  ['limit of x^2 as x approaches 3', 'en', '9'],
  ['x^3 + 2x\'in türevi', 'tr', '3x² + 2', 'Türevi 3x² + 2.'],
  ['x^2 fonksiyonunun türevini bul', 'tr', '2x'],
  ['f(x) = x^2 + 3x için f\'(2) kaçtır', 'tr', '7'],
  ['x^2 integralini al, 0\'dan 3\'e kadar', 'tr', '9'],
  ['sin(x)/x limiti x 0\'a giderken', 'tr', '1'],
  ['y = x^2 eğrisinin x = 3 noktasındaki teğetinin eğimi', 'tr', '6'],
  // number theory
  ['gcd of 48 and 18', 'en', '6'],
  ['lcm of 4 and 6', 'en', '12'],
  ['lcm(4, 6, 10)', 'en', '60'],
  ['is 97 prime', 'en', 'Yes'],
  ['is 91 a prime number', 'en', 'No'],
  ['prime factorisation of 360', 'en', '2³ × 3² × 5'],
  ['divisors of 28', 'en', '1, 2, 4, 7, 14, 28'],
  ['10th fibonacci number', 'en', '55'],
  ['convert 255 to binary', 'en', '11111111'],
  ['1011 in decimal', 'en', '11'],
  ['0x1F in decimal', 'en', '31'],
  ['255 in hex', 'en', 'FF'],
  ['17 mod 5', 'en', '2'],
  ['what is the remainder when 17 is divided by 5', 'en', '2'],
  ['is 7 even', 'en', 'odd'],
  ['12 ile 18\'in ebobu', 'tr', '6'],
  ['EKOK(4, 6)', 'tr', '12'],
  ['97 asal mı', 'tr', 'Evet'],
  ['360\'ın asal çarpanları', 'tr', '2³ × 3² × 5'],
  ['28\'in bölenleri', 'tr', '1, 2, 4, 7, 14, 28'],
  ['10. fibonacci sayısı', 'tr', '55'],
  ['255\'i ikilik tabana çevir', 'tr', '11111111'],
  ['17\'nin 5\'e bölümünden kalan', 'tr', '2'],
  ['12 çift mi', 'tr', 'çift'],
  ['17 mod 5 kaç', 'tr', '2'],
  // instructions and extra sentences around the question
  ['Solve for x: 5x + 7 = 42. Give x as a number.', 'en', 'x = 7'],
  ['What is the derivative of x³ at x = 2?', 'en', 'f′(2) = 12'],
  ['the derivative of sin(x) at x = 0 (radians)', 'en', 'f′(0) = 1'],
  ["f(x) = x^2 + 3x, f'(2)?", 'en', 'f′(2) = 7'],
  ['integral of 2x from 0 to 3', 'en', '9'],
  ['lim x→0 sin(x)/x', 'en', 'The limit is 1'],
  ['Solve 7x = 10, round to 2 decimal places.', 'en', 'x = 1.43'],
  ['What is 10/3? Round to 2 decimal places and show your steps.', 'en', '3.33'],
  ['Hi! I need some help. What is 12 times 7? Explain briefly.', 'en', '84'],
  ['Calculate sqrt(2), as a decimal, round to 3 decimals', 'en', '1.414'],
  ['Solve 3x = 7. Give x as a decimal.', 'en', 'x = 2.3333'],
  ['x^2-5x+6=0 denklemini çöz, adım adım göster', 'tr', 'x = 2 veya x = 3'],
  ["240'ın yüzde 15'i kaç", 'tr', '36'],
  ["yüzde 15'i 240'ın kaçı eder", 'tr', '36'],
  ['100un yüzde 15i', 'tr', '15'],
  ['240ın yüzde 15i', 'tr', '36'],
  ["80'i yüzde 15 artır", 'tr', '92'],
  ['%20 indirimle 150 TL kaç olur', 'tr', '120 TL'],
  ["20, 80'in yüzde kaçı", 'tr', '%25'],
  // word problems
  ['17 apples are shared equally among 5 children. How many does each get?', 'en', 'Each gets 3, and 2 are left over'],
  ['17 elmayı 5 kişi eşit paylaşırsa', 'tr', 'Herkese 3 düşer, 2 artar'],
  ['I have 12 apples, eat 3 and give away 2. How many are left?', 'en', '7 left'],
  ['I have 5 pens and buy 4 more. How many pens do I have now?', 'en', '9'],
  ["12 elmam var, 3'ünü yedim, 2'sini verdim. Kaç elmam kaldı?", 'tr', '7 tane kalır'],
  ["Ali'nin 8 bilyesi var, 3 tane daha buldu, 2 tane kaybetti. Kaç bilyesi var?", 'tr', '9'],
  ['A train goes 90 km/h for 2.5 hours. How far does it go?', 'en', '225 km'],
  ['A car travels 150 km in 2 hours. What is its speed?', 'en', '75 km/h'],
  ['Saatte 60 km hızla giden araç 150 km yolu kaç saatte alır?', 'tr', '2 sa 30 dk'],
  ['My test scores are 70, 80 and 90. What score do I need on the next test to get an average of 85?', 'en', 'You need 100'],
  ['Ali bir sınavda 70, 80 ve 90 aldı. Ortalaması 85 olması için bir sonraki sınavdan kaç almalı?', 'tr', '100 almalısın'],
  ['A jacket costs $80 with 25% off. What is the sale price?', 'en', '$60'],
  ['What is the total for a $45 meal with an 18% tip?', 'en', '$53.10'],
  ['How much is the tip on $45 at 18%?', 'en', '$8.10'],
  ['What is the price of a 200 TL item after a 15% discount?', 'en', '170 TL'],
  ['From 80 to 100, what is the percent change?', 'en', '25% increase'],
  ["50'den 65'e yüzde kaç artış", 'tr', '%30'],
  ['simple interest on $1000 at 5% for 3 years', 'en', '$150'],
  ['$1000 at 5% compounded annually for 3 years, what is the total?', 'en', '$1157.63'],
  ["1000 TL'yi yıllık %5 faizle 3 yıl bileşik faizle yatırırsam", 'tr', '1157,63 TL'],
  ['3 pens cost $4.50. How much do 7 pens cost?', 'en', '$10.50'],
  ['If 5 apples cost 10 TL, how many apples can I buy with 36 TL?', 'en', '18'],
  ['Ali is 12 and his mother is 36. In how many years will the mother be twice as old as Ali?', 'en', 'in 12 years'],
  ["Ali 12 yaşında, annesi 36 yaşında. Kaç yıl sonra annesi Ali'nin iki katı yaşında olur?", 'tr', '12 yıl sonra'],
  ['Tom is 10 years old. How old will he be in 5 years?', 'en', '15'],
  ['Tom, 30 yaşında. 5 yıl önce kaç yaşındaydı?', 'tr', '25'],
  ['A can do a job in 6 hours and B can do it in 3 hours. How long will it take them together?', 'en', '2 hours'],
  ['Ali bir işi 6 saatte, Veli 3 saatte yapabiliyor. Birlikte kaç saatte bitirirler?', 'tr', '2 saat'],
  ['A bag has 5 red, 3 blue and 2 green balls. What is the probability of drawing a red ball?', 'en', '1/2 = 0.5 = 50%'],
  ['Torbada 5 kırmızı, 3 mavi ve 2 yeşil top var. Rastgele çekilen bir topun kırmızı olma olasılığı kaçtır?', 'tr', '1/2 = 0,5 = 50%'],
  ['What is the probability that two dice sum to 7?', 'en', '1/6'],
  ['What is the probability of getting at least one six when rolling two dice?', 'en', '11/36'],
  ['What is the probability of rolling an even number on a die?', 'en', '1/2'],
  ['What is the probability of exactly 3 heads in 5 fair coin flips?', 'en', '5/16'],
  ['5 kez para atılıyor, tam 3 yazı gelme olasılığı kaçtır?', 'tr', '5/16'],
  ['How many ways can I choose 3 people from 10?', 'en', '120'],
  ['10 kişiden 3 kişilik komite kaç farklı şekilde seçilir?', 'tr', '120'],
  ['How many handshakes among 12 people?', 'en', '66'],
  ['How many different arrangements of the letters of the word MISSISSIPPI are there?', 'en', '34650'],
  ['MATEMATİK kelimesinin harfleriyle kaç farklı sözcük dizilebilir?', 'tr', '45360'],
  ['Three consecutive integers sum to 42. What are they?', 'en', '13, 14, 15'],
  ['Toplamı 42 olan ardışık 3 tam sayıyı bulun.', 'tr', '13, 14, 15'],
  ['How many socks must I take from a drawer with 4 colours to guarantee a pair?', 'en', 'You must take 5'],
  ['In a class of 30 students, 18 play football, 15 play basketball and 7 play both. How many play neither?', 'en', '4 are in neither'],
  ["Sınıfta 30 öğrenci var, 18'i futbol, 15'i basketbol oynuyor, 7'si ikisini de oynuyor. Hiçbirini oynamayan kaç kişi?", 'tr', '4 kişi'],
  // logic
  ['Ali is taller than Ben. Ben is taller than Cem. Who is the shortest?', 'en', 'Cem is the shortest'],
  ['Ali is taller than Ben. Ben is taller than Cem. Is Ali taller than Cem?', 'en', 'Yes'],
  ["Ali Ben'den daha uzun. Ben Cem'den daha uzun. En kısa kim?", 'tr', 'Cem en kısa'],
  ['All cats are animals. All animals are living things. Are all cats living things?', 'en', 'Yes'],
  ['Some cats are black. Are all cats black?', 'en', 'does not follow'],
  ['Bütün kediler hayvandır. Bütün hayvanlar canlıdır. Bütün kediler canlı mıdır?', 'tr', 'Evet, bütün kediler canlıdır'],
  ['If it rains, the ground is wet. The ground is not wet. Did it rain?', 'en', 'No.'],
  ['If it rains the ground is wet. It rains. Is the ground wet?', 'en', 'Yes.'],
  ['If it rains, the ground is wet. The ground is wet. Did it rain?', 'en', 'cannot be concluded'],
  ['Yağmur yağarsa yer ıslanır. Yer ıslak değil. Yağmur yağdı mı?', 'tr', 'Hayır'],
  // dates (the clock is fixed at Thursday, 10 December 2026)
  ['What day of the week was 15 March 2020?', 'en', 'Sunday'],
  ['12 Aralık 2026 hangi güne denk geliyor?', 'tr', 'Cumartesi'],
  ['How many days between 1 January 2020 and 1 March 2020?', 'en', '60 days'],
  ['1 Ocak 2020 ile 1 Mart 2020 arasında kaç gün var', 'tr', '60 gün'],
  ['What date is 45 days after 1 March 2024?', 'en', 'Monday, April 15, 2024'],
  ['100 days from today', 'en', 'Saturday, March 20, 2027'],
  ['bugünden 30 gün sonra hangi tarih', 'tr', '9 Ocak 2027 Cumartesi'],
  ['How many days until 25 December 2026?', 'en', '15 days'],
  ['Is 2024 a leap year?', 'en', 'Yes'],
  ['2100 artık yıl mı?', 'tr', 'Hayır'],
  ['I was born in 1990. How old am I?', 'en', '36'],
  ['1990 doğumluyum, kaç yaşındayım', 'tr', '36'],
  ['yarın hangi gün', 'tr', '11 Aralık 2026 Cuma'],
  // regressions: counts and totals bound to the right roles, weekday arithmetic from a stated weekday
  ['The sum of three consecutive integers is 45. What is the middle integer?', 'en', 'The middle integer is 15'],
  ['four consecutive even numbers add up to 100', 'en', '22, 24, 26, 28'],
  ['The sum of 3 consecutive integers is 45, what is the largest?', 'en', '16'],
  ['ardışık 3 sayının toplamı 45, ortadaki kaçtır?', 'tr', 'Ortadaki sayı 15'],
  ['What is the derivative of eˣ at x = 0?', 'en', 'f′(0) = 1'],
  ['what is 5 · 4', 'en', '20'],
  ['If today is Monday, what day number is it in a Monday=1 through Sunday=7 scheme 10 days from now?', 'en', 'day 4 (Thursday)'],
  ['If yesterday was Friday, what day is tomorrow?', 'en', 'Tomorrow is Sunday'],
  ['Today is Saturday. What day was it 3 days ago?', 'en', 'Wednesday'],
  ['If today is Monday, what day is it in 2 weeks?', 'en', 'Monday'],
  ['Bugün salı ise 9 gün sonra hangi gün?', 'tr', 'perşembe'],
  ['dün cuma idiyse yarın hangi gün', 'tr', 'Yarın pazar'],
  // word-problem schemas: relations, ratios, rates, pipes, two periods, geometry, shopping, groups, units, clock
  ['Tom has 3 times as many marbles as Sam. Together they have 48. How many does Sam have?', 'en', 'Sam has 12'],
  ['Anna has twice as many stickers as Ben. Together they have 36 stickers. How many does Ben have?', 'en', 'Ben has 12'],
  ['Mia is 5 years younger than Leo. The sum of their ages is 27. How old is Leo?', 'en', 'Leo is 16 years old'],
  ['Jack has 12 more cards than Kim. Together they have 50 cards. How many cards does Kim have?', 'en', 'Kim has 19'],
  ['Tom has 3 times as many marbles as Sam. The difference between them is 20. How many does Sam have?', 'en', 'Sam has 10'],
  ['Ali is 4 years older than Veli. The sum of their ages is 30. How old is Ali?', 'en', 'Ali is 17 years old'],
  ['Mert has half as many cards as Deniz. Together they have 45 cards. How many does Deniz have?', 'en', 'Deniz has 30'],
  ['Lena is 3 years older than Max. Together their ages add up to 25. How old is Max?', 'en', 'Max is 11 years old'],
  ["Ali'nin yaşı Veli'nin yaşının 3 katıdır. İkisinin yaşları toplamı 40 ise Veli kaç yaşındadır?", 'tr', 'Veli 10 yaşındadır'],
  ["Ali Veli'den 4 yaş büyüktür. Yaşları toplamı 30 ise Ali kaç yaşındadır?", 'tr', 'Ali 17 yaşındadır'],
  ["Ayşe'nin parası Zeynep'in parasının 2 katıdır. Toplam 90 TL ise Zeynep'te kaç TL vardır?", 'tr', 'Zeynep için sonuç 30'],
  ['If the ratio of boys to girls is 3:5 and there are 40 students, how many girls are there?', 'en', '25 girls'],
  ['The ratio of red to blue marbles is 2:3 and there are 30 marbles. How many blue marbles are there?', 'en', '18 blue'],
  ['The ratio of cats to dogs is 2:5. There are 10 cats. How many dogs are there?', 'en', '25 dogs'],
  ['Apples, pears and plums are in the ratio 2:3:5. There are 50 fruits in all. How many plums are there?', 'en', '25 plums'],
  ['The ratio of apples to pears is 2:3 and there are 40 fruits. How many more pears than apples are there?', 'en', '8 more pears than apples'],
  ['The ratio of flour to sugar is 5:2. If 21 cups of flour are used, how many cups of sugar are needed?', 'en', '8.4 cups of sugar'],
  ['Sınıftaki kız ve erkek öğrencilerin oranı 3:5. Sınıfta 40 öğrenci varsa kaç kız öğrenci vardır?', 'tr', '15 kız'],
  ['Kız ve erkek öğrencilerin oranı 3:5. 12 kız öğrenci varsa kaç erkek öğrenci vardır?', 'tr', '20 erkek'],
  ['A recipe needs 3 eggs for 12 cookies. How many eggs for 30 cookies?', 'en', '7.5 eggs'],
  ['A recipe needs 3 eggs for 12 cookies. How many cookies can I make with 30 eggs?', 'en', '120 cookies'],
  ['A car uses 6 liters per 100 km. How much fuel for 350 km?', 'en', '21 liters'],
  ['If a worker earns $15 an hour and works 7.5 hours, how much do they earn?', 'en', '$112.50'],
  ['A printer prints 12 pages per minute. How many pages does it print in 7 minutes?', 'en', '84 pages'],
  ['A tank holds 500 liters and drains at 20 liters per minute. How long until it is empty?', 'en', '25 minutes'],
  ['A machine makes 40 bolts per hour. How long does it take to make 300 bolts?', 'en', '7.5 hours'],
  ['A plane flies 900 km in 1.5 hours. How far does it fly in 4 hours?', 'en', '2400 km'],
  ['Saatte 15 TL kazanan bir işçi 7,5 saat çalışırsa kaç TL kazanır?', 'tr', '112,50 TL'],
  ["Bir araç 100 km'de 6 litre yakıt harcıyor. 350 km'de kaç litre yakıt harcar?", 'tr', '21 litre'],
  ['3 yumurta ile 12 kurabiye yapılıyor. 30 kurabiye için kaç yumurta gerekir?', 'tr', '7,5 yumurta'],
  ['Two pipes fill a tank in 3 hours and 6 hours. How long together?', 'en', '2 hours'],
  ['Two pipes fill a tank in 4 hours and 6 hours. How long together?', 'en', '2.4 hours (2 hours 24 minutes)'],
  ['One pipe fills a tank in 4 hours and another fills it in 12 hours. How long do they take together?', 'en', '3 hours'],
  ['A pipe fills a pool in 6 hours and a drain empties it in 12 hours. If both are open, how long to fill the pool?', 'en', '12 hours'],
  ['Bir havuzu iki musluk 3 saatte ve 6 saatte dolduruyor. İkisi birlikte kaç saatte doldurur?', 'tr', '2 saat'],
  ['Sara read 24 pages on Monday and twice as many on Tuesday. How many pages did she read in total?', 'en', '72 pages'],
  ['A store sold 120 apples on Monday and 15% more on Tuesday. How many on Tuesday?', 'en', '138 apples'],
  ['Mia baked 40 cookies on Friday and half as many on Saturday. How many cookies did she bake in all?', 'en', '60 cookies'],
  ['A shop sold 200 shirts on Monday and 10% fewer on Tuesday. How many shirts did it sell on Tuesday?', 'en', '180 shirts'],
  ['Tim ran 5 miles on Monday and 3 more on Tuesday. How many miles did he run altogether?', 'en', '13 miles'],
  ['Zeynep Pazartesi 24 sayfa okudu, Salı günü iki katı okudu. Toplam kaç sayfa okudu?', 'tr', '72 sayfa'],
  ['John had 50 dollars. He spent 18 dollars on lunch and 12 on a book. How much is left?', 'en', '$20'],
  ['A rectangle has a perimeter of 30 cm and a length of 9 cm. What is its width?', 'en', '6 cm'],
  ['A rectangle is 9 cm by 4 cm. What is its area?', 'en', '36 cm²'],
  ['What is the perimeter of a rectangle with length 12 and width 5?', 'en', '34'],
  ['A rectangle has an area of 54 cm² and a width of 6 cm. What is its length?', 'en', '9 cm'],
  ['A square has a side of 7 m. What is its area?', 'en', '49 m²'],
  ['The perimeter of a square is 36 cm. What is its side?', 'en', '9 cm'],
  ['What is the area of a triangle with base 10 cm and height 6 cm?', 'en', '30 cm²'],
  ['What is the area of a circle with radius 5?', 'en', '78.54'],
  ['What is the circumference of a circle with a diameter of 10 cm?', 'en', '31.42 cm'],
  ['A cube has sides of 3 cm. What is its volume?', 'en', '27 cm³'],
  ['A box is 2 m by 3 m by 4 m. What is its volume?', 'en', '24 m³'],
  ['What is the surface area of a cube with side 2 cm?', 'en', '24 cm²'],
  ["Bir dikdörtgenin uzun kenarı 9 cm, kısa kenarı 4 cm. Alanı kaç cm²'dir?", 'tr', '36 cm²'],
  ["Bir karenin bir kenarı 5 cm ise çevresi kaç cm'dir?", 'tr', '20 cm'],
  ["Yarıçapı 5 cm olan dairenin alanı kaç cm²'dir?", 'tr', '78,54 cm²'],
  ['A pen costs $2 and a notebook costs $5. How much do 4 pens and 3 notebooks cost?', 'en', '$23'],
  ['Pens cost $2 each and notebooks cost $5 each. What is the total for 4 pens and 3 notebooks?', 'en', '$23'],
  ['Bir kalem 4 lira, bir defter 11 lira. 3 kalem ve 2 defter kaç lira?', 'tr', '34 lira'],
  ['Kalemin tanesi 4 TL, defterin tanesi 11 TL. 3 kalem ve 2 defter kaç TL eder?', 'tr', '34 TL'],
  ['There are 50 students and 20% are boys. How many girls are there?', 'en', '40 girls'],
  ['There are 200 people at a party and 35% are children. How many adults are there?', 'en', '130 adults'],
  ['A class has 30 students and 40% are girls. How many are girls?', 'en', '12 girls'],
  ["Bir sınıfta 30 öğrenci var, %40'ı kız. Kaç erkek öğrenci var?", 'tr', '18 erkek öğrenci'],
  ['How many minutes are in 3.5 hours?', 'en', '210 minutes'],
  ['How many seconds are in a day?', 'en', '86400 seconds'],
  ['How many days are in 3 weeks?', 'en', '21 days'],
  ['Bir günde kaç saniye vardır?', 'tr', '86400 saniye'],
  ['3,5 saat kaç dakikadır?', 'tr', '210 dakika'],
  ['Water flows at 5 liters per minute. How many liters in 2 hours?', 'en', '600 liters'],
  ['A pen costs 3 and a book costs 12. How much for 2 pens and a book?', 'en', '18'],
  ['A rectangle has a width of 4 and an area of 20. What is its perimeter?', 'en', '18'],
  ['A clock shows 3:15. What is the angle between the hands?', 'en', '7.5°'],
  ['What is the angle between the hour and minute hands at 6:40?', 'en', '40°'],
  ['What is the angle between the hands of a clock at 9:00?', 'en', '90°'],
  ["Saat 3:30'da akrep ile yelkovan arasındaki açı kaç derecedir?", 'tr', '75°'],
];
const plain = (x) => String(x).replace(/[−–]/g, '-');
const endsOnResult = (r) => {
  const last = plain(r.steps.at(-1));
  return last.includes(plain(r.text.split('\n')[0])) || plain(r.answer).replace(/^x = /, '').split(/[\s,]+/).filter(Boolean).every((tok) => new RegExp(`(?<![\\p{L}\\d])${tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?![\\p{L}\\d])`, 'iu').test(last));
};
const failures = [];
for (const [prompt, lang, expected, fragment] of POSITIVE) {
  let r;
  try { r = solve(prompt, { lang, now: NOW }); } catch (e) { failures.push(`${prompt}: threw ${e.stack.split('\n').slice(0, 3).join(' | ')}`); continue; }
  if (!r) { failures.push(`${prompt}: no answer`); continue; }
  if (!(r.text.includes(expected) || r.answer.includes(expected))) failures.push(`${prompt}: expected ${expected}, got ${JSON.stringify(r.text)} / ${r.answer}`);
  else if (fragment && !r.text.includes(fragment)) failures.push(`${prompt}: text ${JSON.stringify(r.text)} lacks ${fragment}`);
  else if (r.steps.length && !endsOnResult(r)) failures.push(`${prompt}: last step ${JSON.stringify(r.steps.at(-1))} does not state ${r.answer}`);
  else if (r.source !== 'solve' || !(r.confidence > 0 && r.confidence <= 1) || !Array.isArray(r.steps) || !r.facts?.length) failures.push(`${prompt}: malformed answer`);
}
assert.equal(failures.length, 0, `${failures.length} failing\n${failures.slice(0, 25).map((x) => x.slice(0, 260)).join('\n')}`);
assert.ok(POSITIVE.length >= 80 && POSITIVE.filter((p) => p[1] === 'tr').length >= 20);

// Turkish output uses a decimal comma and Turkish words
assert.equal(solve('10 bölü 4', { lang: 'tr' }).answer, '2,5');
assert.match(solve('x^2 - 7x + 12 = 0').text, /^x = 3 or x = 4\n\n1\. /);
assert.match(solve('x^2 - 7x + 12 = 0', { lang: 'tr' }).text, /x = 3 veya x = 4/);
assert.equal(solve('solve 5x + 7 = 42').steps.length, 2);

// follow-ups
let r = solve('derivative of x^3 + 2x');
r = solve('and at x = 3?', { state: r.state });
assert.match(r.text, /′\(3\) = 29/);
r = solve('f(x) = x^2 + 1, what is f(2)');
assert.match(r.text, /= 5/);
r = solve('what about x = 5?', { state: r.state });
assert.match(r.text, /= 26/);
r = solve('what is 12 times 7');
r = solve('now multiply that by 4', { state: r.state });
assert.equal(r.answer, '336');
r = solve('bunu 3\'e böl', { lang: 'tr', state: r.state });
assert.equal(r.answer, '112');
r = solve('subtract 12', { state: r.state });
assert.equal(r.answer, '100');
r = solve('what is that squared', { state: r.state });
assert.equal(r.answer, '10000');
r = solve('x^2 - 5x + 6 = 0');
r = solve('and the other root?', { state: { ...solve('the larger root of x^2 - 5x + 6 = 0').state } });
assert.match(r.text, /x = 2/);
assert.equal(solve('now multiply that by 4', { state: { source: 'know', kind: 'capital' } }), null);
assert.equal(solve('now multiply that by 4'), null);

// negatives: prose that merely contains numbers or maths words, and requests for the language model
const NEGATIVE = [
  'I have 3 cats', 'Write a story about 2 friends', 'In 1923 the republic was founded', 'Top 5 tips for sleep',
  'Explain how a 3D printer works', 'What is the capital of France?', 'Write a poem about Paris', 'Tell me a story about 3 bears',
  'I have 2 cats, name them', 'What do you think about Germany?', 'Give me 5 ideas for a birthday party', 'Hello, how are you?',
  'What is photosynthesis?', 'Who wrote Hamlet?', 'Explain what a derivative is in finance', 'What is an equation?',
  'Tell me about the history of calculus', 'Why is the sky blue?', 'My favorite number is 7', 'I need 12 eggs for the recipe',
  'The meeting is at 10:30 on Friday', 'Call me at 555 1234', 'What is the limit of my credit card?', 'How do I solve a Rubik\'s cube?',
  'Can you help me solve my problem?', 'What is the meaning of life?', 'Translate "good morning" to Turkish', 'Summarize this article about 5 historic events',
  'List 3 fruits that are red', 'What is 2 + 2 for my plan?', 'x marks the spot', 'Who is the 44th president of the United States?',
  'Is it okay to eat 3 meals a day?', 'How many people live in Turkey?', 'Is Paris a city?', 'What is the derivative of my feelings?',
  'Merhaba, nasılsın?', 'Bana 3 kedi hakkında bir hikaye yaz', '1923\'te cumhuriyet ilan edildi', 'Uyku için 5 öneri ver',
  'Fransa\'nın başkenti neresi?', '3 arkadaşım var', 'Bir şiir yaz', 'Türkiye\'de kaç il var?', 'Sence hangisi daha iyi?',
  'Python ile 5 satırlık bir döngü yaz', 'prime minister of Canada', 'What is a prime number?', 'Is 7 your lucky number?',
  'Write a function to compute the gcd', 'The remainder of the cake was eaten', 'half of my friends came', 'what is the average rainfall in Spain',
  'hex color for red', 'convert this paragraph to a list', '2024-12-10', '12/10/2026', 'integral part of the plan', 'Find me a good restaurant',
  // stage 2: prose that mentions shares, trips, prices, ages, dates or puzzles but asks for something else
  'Tell me a story about 5 friends who share 17 sweets', 'My friend lives 150 km away, tell me about the city', 'I spent 2 hours at 60 km/h of pure joy',
  'What is the best discount strategy for a shop?', 'I love 20% of the people in my class', 'Is it a good idea to invest money at 5% interest?',
  'How old is the universe?', 'Who was born in 1990?', 'What day is it today in Tokyo time zone? Explain time zones.', 'I was born in Ankara and I am 30 years old, write a bio',
  'How many people share a birthday in a room of 30?', 'Explain probability with an example of 2 dice', 'If you could have any superpower, what would it be? Explain why.',
  'If it is Monday tomorrow will be Tuesday. Is it Monday today?', 'Some people like tea. Are all people tea lovers?', 'Ali is taller than Ben. Who is the nicest?',
  'Ali is taller than Ben. Cem is taller than Dan. Who is the tallest?', 'Ali is taller than Ben. Ben is younger than Cem. Who is the oldest?', 'How many ways can I decorate my room?',
  'What is the probability of rain tomorrow?', 'A bag has 5 red and 3 blue balls. Tell me a joke.', 'Karanlıkta 3 renk çorap var, şiir yaz', 'Maaşıma %20 zam yapıldı, mutluyum',
  'What is the capital of France? Round to 2 decimal places.', 'How many days are there in a year?', 'How many days until my birthday?', 'How many months between January and March?',
  'All cats are animals. Are all dogs animals?', 'Write a story about a train that goes 90 km/h for 2 hours', 'My two dice game is fun',
  'Ali and Veli worked together for 6 hours and 3 days on the project', 'Write about how both of my 2 sisters can do the job in 3 hours', 'What is the probability that it will snow, given 5 red leaves?',
  'A bag with 5 red and 3 blue balls was found at the beach', 'How many ways are there to learn 3 languages?', 'Choose 3 colours for my 10 room walls', 'Three friends consecutive 5 days sum up my week',
  'Guarantee me a 4 colour palette please', 'Both of my 20 friends like 10 movies', 'What is the sum of my 2 pens and 3 pencils?', '5 kişi 3 gün birlikte çalıştı', 'Tell me about the 2 coins I flipped 3 times',
  'How many handshakes happened at the 2020 summit?',
  '17 elmayı 5 kişiye hediye ettim', 'Yarın yağmur yağarsa ne yapmalıyım?',
  // a character the parser does not know makes the whole question unanswerable
  '2 ¤ 3', 'what is 2 + 3 §', 'derivative of x² ‡ 1', 'derivative of x^2 @ 3', 'derivative of x^2 # 3', 'solve 2x + 1 ¿ = 5', 'solve 2x+3¤=7', 'derivative of x² at x = 3 ♣',
  'integral of x ☃ from 0 to 1', 'limit of sin(x)/x ♥ as x→0', 'what is 12 times ☃ 7', 'what is 7 ¤ 8 divided by 2', 'derivative of x^2 + 3¤x', 'solve x² − 4 = 0 ☆', 'what is 3 ⊗ 4',
  'Sum of two consecutive numbers is 7 and 5', 'If today is Monday, is tomorrow Tuesday?', 'Today is Tuesday. Tell me a joke.',
  // word-problem schemas: near misses that must stay unanswered
  'Tom has 3 times as many marbles as Sam. Together they have 50. How many does Sam have?',
  'Ali is 4 years older than Veli. The sum of their ages is 30. How old will Ali be in 5 years?',
  'Tom has 3 times as many marbles as Sam. How many does Sam have?',
  'Tom has 3 times as many marbles as Sam. Together they have 48. How many do they have each?',
  'The ratio of boys to girls is 3:5 and there are 41 students. How many girls are there?',
  'The ratio of boys to girls is 3:5. 16 students are absent. How many girls are there?',
  'The ratio of boys to girls is 3:5 and there are 12 more girls than boys. How many girls are there?',
  'The ratio of cats to dogs is 2:5. There are 10 cats. How many birds are there?',
  'Mix the paint in the ratio 3:5, then pour 40 liters. How much of the second color?',
  'A car uses 6 liters per 100 km. How much does it cost for 350 km?',
  'A car uses 6 liters per 100 km. How much fuel for 30 minutes?',
  'A worker earns $15 an hour. How much will they earn in a good week?',
  'I walk 3 km per hour and my dog walks 5 km per hour. How far do we walk in 2 hours?',
  'Two pipes fill a tank in 3 hours and 6 hours. How long does one pipe take?',
  'A pipe fills a tank in 3 hours and a drain empties it in 6 hours. How long to fill it?',
  'Two pipes fill a tank in 3 hours and 6 hours. Together they cost 20 dollars. How long?',
  'Sara read 24 pages on Monday and twice as many on Tuesday. How many pages did she read on Wednesday?',
  'A store sold 125 apples on Monday and 15% more on Tuesday. How many on Tuesday?',
  'A rectangle has a perimeter of 30 cm. What is its width?',
  'A rectangle has an area of 54 and a perimeter of 30. What is its length?',
  'A cube has sides of 3 cm. What is its surface and its volume?',
  'A circle has radius 5 and diameter 12. What is the area?',
  'Tell me about rectangles with a perimeter of 30 cm and a length of 9 cm',
  'A pen costs $2. How much do 3 pens cost with 10% off?',
  'A pen costs $2 and a notebook costs $5. I paid with a $20 bill. How much change do I get?',
  'A pen costs $2 and a notebook costs $5. How much do 3 pens and 2 erasers cost?',
  'There are 50 students and 20% are boys. How many are tall?',
  'There are 30 apples and 35% are red. How many are green?',
  'There are 30 students and 35% are boys. How many girls are there?',
  'A pen costs 3 and a book costs 12. How much for 2 pens and an eraser?', 'A pen costs 3 and a book costs 12. How much for the pens?',
  'How many hours are in 3 months?', 'How many minutes are in a meeting of 3 people?',
  'What is the angle between the hands of a clock at 25:70?', 'What is the reflex angle between the hands at 3:15?',
  'The clock shows 3:15, what time is it in Tokyo?', 'The angle of a triangle is 60 degrees. What is the other angle?',
  'Kalem 4 lira. Defter 11 lira. 3 kalem ve 2 defter ve 1 silgi kaç lira?', "Sınıfta 30 öğrenci var, %40'ı kız. Kaç öğretmen var?",
  'Ali Veli\'den 4 yaş büyüktür. Ali kaç yaşındadır?', 'Bir havuzu iki musluk 3 saatte ve 6 saatte dolduruyor. Kaç musluk var?',
  'sum', 'derivative', 'x', '12', '', '   ',
];
assert.ok(NEGATIVE.length >= 40);
const falseHits = NEGATIVE.filter((prompt) => solve(prompt, { now: NOW }) !== null).map((prompt) => `${prompt} -> ${JSON.stringify(solve(prompt, { now: NOW })?.text)}`);
assert.equal(falseHits.length, 0, `\nshould be null:\n${falseHits.join('\n')}`);

// every answer is JSON-serialisable and never throws on odd input
for (const junk of ['x^^2 = 3', '((((((', '1/0', '0^0', 'solve x = x', '9'.repeat(400), 'derivative of', 'solve = 5', "f'()", 'limit of as', '∫', '1 +', 'sqrt(-4)', 'ln(0)', '2^99999']) {
  const out = solve(junk);
  if (out) JSON.parse(JSON.stringify(out));
}

// speed: average over a mixed batch
const MIX = POSITIVE.map((p) => [p[0], p[1]]).concat(NEGATIVE.map((p) => [p, 'en']));
const start = performance.now();
const rounds = Math.ceil(1000 / MIX.length);
let calls = 0;
for (let i = 0; i < rounds && calls < 1000; i++) for (const [p, lang] of MIX) { if (calls++ >= 1000) break; solve(p, { lang, now: NOW }); }
const avg = (performance.now() - start) / calls;
assert.ok(avg < 2, `average ${avg.toFixed(3)} ms per call is too slow`);
console.log(`mind_solve ok: ${POSITIVE.length} positive (${POSITIVE.filter((p) => p[1] === 'tr').length} Turkish), ${NEGATIVE.length} negative, avg ${avg.toFixed(3)} ms over ${calls} calls`);
