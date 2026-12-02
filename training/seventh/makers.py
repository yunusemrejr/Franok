"""Seeded synthetic maker requests and Pick spans."""
import re

PICK = ('none', 'label', 'value', 'topic')
TAG = re.compile(r'«([lvt]):(.*?)»')
ASCII = str.maketrans('çğıöşüÇĞİÖŞÜ', 'cgiosuCGIOSU')

SUBJECTS = {
'en': {
'night': 'jazz night|rock concert|cinema club|stargazing evening|astronomy lecture|midnight party|film festival|night market|live music night|observatory opening',
'warm': 'bakery opening|coffee morning|autumn fair|family dinner|bookshop opening|bread workshop|tea party|harvest supper|reading club|neighborhood cafe',
'cool': 'ocean cleanup|winter swim|technology fair|science exhibition|swimming class|marine research|robotics workshop|ice skating|aquarium visit|water conservation',
'earth': 'community garden|hiking trip|farmers market|forest walk|camping weekend|seed swap|tree planting|local farm|nature workshop|wildflower walk',
'vivid': 'summer festival|clearance sale|children’s party|street carnival|sports day|school fair|football tournament|dance contest|summer parade|art market',
'soft': 'wedding reception|baby shower|spa day|yoga class|lullaby night|bridal shower|meditation retreat|flower arranging|sleep workshop|quiet reading hour'},
'tr': {
'night': 'caz gecesi|rock konseri|sinema kulübü|yıldız gözlemi|astronomi söyleşisi|gece partisi|film festivali|gece pazarı|canlı müzik gecesi|gözlemevi açılışı',
'warm': 'fırın açılışı|kahve buluşması|sonbahar şenliği|aile yemeği|kitapçı açılışı|ekmek atölyesi|çay daveti|hasat yemeği|okuma kulübü|mahalle kafesi',
'cool': 'sahil temizliği|kış yüzmesi|teknoloji fuarı|bilim sergisi|yüzme dersi|deniz araştırması|robotik atölyesi|buz pateni|akvaryum gezisi|su tasarrufu',
'earth': 'mahalle bahçesi|doğa yürüyüşü|çiftçi pazarı|orman gezisi|kamp hafta sonu|tohum takası|ağaç dikimi|yerel çiftlik|doğa atölyesi|kır çiçekleri yürüyüşü',
'vivid': 'yaz festivali|yaz indirimi|çocuk partisi|sokak karnavalı|spor günü|okul şenliği|futbol turnuvası|dans yarışması|yaz geçidi|sanat pazarı',
'soft': 'düğün daveti|bebek partisi|spa günü|yoga dersi|ninni gecesi|gelin partisi|meditasyon kampı|çiçek düzenleme|uyku atölyesi|sessiz okuma saati'}}

LABELS = {
'en': ('Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec', 'Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday', 'tea|coffee|milk|water|juice|orange juice|green tea|iced coffee', 'apple|banana|pear|peach|plum|grape|mango|dragon fruit', 'London|Paris|Berlin|Rome|Madrid|Lisbon|Boston|New York', 'Lions|Tigers|Bears|Eagles|Wolves|Falcons|Red Hawks|Blue Stars', 'phone|tablet|laptop|camera|speaker|headphones|smart watch|desk lamp', 'rent|food|travel|fuel|books|health|phone bill|school fees', 'math|science|history|English|music|art|physical education|computer science'),
 'tr': ('Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık', 'Pazartesi|Salı|Çarşamba|Perşembe|Cuma|Cumartesi|Pazar', 'çay|kahve|süt|su|ayran|meyve suyu|yeşil çay|soğuk kahve', 'elma|muz|armut|şeftali|erik|üzüm|mango|ejder meyvesi', 'Ankara|İzmir|Bursa|Adana|Antalya|Konya|İstanbul|Eskişehir', 'Aslanlar|Kaplanlar|Kartallar|Şahinler|Kurtlar|Yıldızlar|Mavi Takım|Kırmızı Takım', 'telefon|tablet|bilgisayar|kamera|hoparlör|kulaklık|akıllı saat|masa lambası', 'kira|gıda|ulaşım|yakıt|kitap|sağlık|telefon faturası|okul masrafı', 'matematik|fen|tarih|Türkçe|müzik|resim|beden eğitimi|bilgisayar bilimi')}
TOPICS = {'en': 'monthly sales|weekly attendance|drink orders|fruit sales|city populations|team scores|product sales|household expenses|exam results|daily visitors', 'tr': 'aylık satışlar|haftalık katılım|içecek siparişleri|meyve satışları|şehir nüfusları|takım puanları|ürün satışları|ev giderleri|sınav sonuçları|günlük ziyaretçiler'}
THINGS = {'en': 'poster|card|banner|flyer|invitation|badge|cover|sign', 'tr': 'poster|afiş|kart|davetiye|pankart|kapak|rozet'}
UNITS = {'en': [('km','miles'),('meters','feet'),('inches','cm'),('kg','pounds'),('grams','ounces'),('fahrenheit','celsius'),('liters','gallons'),('hours','minutes'),('acres','hectares'),('mph','km/h'),('megabytes','gigabytes')], 'tr': [('km','mil'),('metre','fit'),('inç','cm'),('kilo','pound'),('gram','ons'),('fahrenheit','santigrat'),('litre','galon'),('saat','dakika'),('dönüm','hektar'),('mph','km/h'),('megabayt','gigabayt')]}
TONES = {'en': {'night':'dark', 'warm':'warm colours', 'soft':'pastel', 'vivid':'bright colours', 'cool':'blue tones', 'earth':'natural green tones'}, 'tr': {'night':'koyu', 'warm':'sıcak renklerle', 'soft':'pastel', 'vivid':'rengârenk', 'cool':'mavi tonlarda', 'earth':'doğal yeşil'}}

def tag(kind, text):
    return f'«{kind}:{text}»'

def number(rng, lang):
    kind = rng.randrange(4)
    if kind < 2:
        return str(rng.randint(1, 999))
    if kind == 2:
        sep = ',' if lang == 'tr' else '.'
        return f'{rng.randint(1, 99)}{sep}{rng.randint(1, 99)}'
    sep = '.' if lang == 'tr' else ','
    return f'{rng.randint(1, 9)}{sep}{rng.randint(0, 999):03d}'

def finish(rng, lang, text, intent, decision, tone=None):
    if lang == 'tr' and rng.random() < .15:
        text = text.translate(ASCII)
    if rng.random() < .25:
        pos = 0
        while pos < len(text):
            if text[pos] == '«':
                pos += 3
            if pos < len(text) and text[pos].isalpha():
                letter = text[pos].translate(str.maketrans({'İ':'i','I':'ı'})) if lang == 'tr' else text[pos]
                text = text[:pos] + letter.lower() + text[pos+1:]
                break
            pos += 1
        text = text.rstrip('.!?')
    pieces, spans, cursor, size = [], [], 0, 0
    for match in TAG.finditer(text):
        prefix = text[cursor:match.start()]
        pieces.append(prefix)
        size += len(prefix)
        value = match.group(2)
        pieces.append(value)
        spans.append((size, size + len(value), {'l':'label','v':'value','t':'topic'}[match.group(1)]))
        size += len(value)
        cursor = match.end()
    pieces.append(text[cursor:])
    user = ''.join(pieces)
    last = 0
    for start, end, kind in spans:
        fragment = user[start:end]
        assert start >= last and fragment and fragment == fragment.strip()
        assert fragment[0].isalnum() and fragment[-1].isalnum()
        if kind == 'value':
            assert re.fullmatch(r'\d+(?:[.,]\d+)*', fragment)
            float(fragment.replace(',', '').replace('.', ''))
        last = end
    result = {'user': user, 'reply': None, 'spans': spans, 'intent': intent, 'decision': decision, 'format': 'value' if decision != 'answer' else None, 'tone': tone}
    if decision != 'answer':
        result['reply'] = reply_text(result, lang)
    return result

def chart(rng, lang):
    generic = rng.random() < .3
    if lang == 'en':
        kind = rng.choice(('chart','graph','plot') if generic else ('bar chart','column chart','line chart','pie chart','donut chart'))
    else:
        kind = rng.choice(('grafik',) if generic else ('sütun grafiği','çubuk grafiği','çizgi grafiği','pasta grafiği','halka grafiği'))
    topic = tag('t', rng.choice(TOPICS[lang].split('|'))) if rng.random() < .5 else None
    pool = rng.choice(LABELS[lang]).split('|')
    n = rng.randint(2, 8)
    labels = rng.sample(pool, min(n, len(pool)))
    while len(labels) < n:
        labels.append(rng.choice(pool))
    values_only = rng.random() < .1
    items = []
    for label in labels:
        value = tag('v', number(rng, lang)) + rng.choice(('', '', '', '%', '₺' if lang == 'tr' else '$'))
        if values_only:
            items.append(value)
        else:
            label = tag('l', label)
            items.append(rng.choice((f'{label} {value}', f'{label}: {value}', f'{label} = {value}', f'{label} ({value})')))
    sep = rng.choice((', ', '; ', ' ve ' if lang == 'tr' else ' and ', '\n'))
    data = sep.join(items)
    if lang == 'en':
        patterns = ['{k} of {t}: {d}.', 'Make a {k} for {t}: {d}.', 'Plot {t} as a {k}: {d}.', 'Show {t} as a {k}: {d}.', 'Draw a {k} of {t}: {d}.', '{t} as a {k}: {d}.', 'For {t}, make a {k}: {d}.', 'Create a {k} showing {t}: {d}.'] if topic else ['{k}: {d}.', 'Make a {k}: {d}.', 'Plot these as a {k}: {d}.', 'Draw a {k}: {d}.', 'Show these as a {k}: {d}.', 'Create a {k}: {d}.', 'Turn these into a {k}: {d}.', '{d} — make a {k}.']
    else:
        patterns = ['{t} için {k}: {d}.', '{t} için {k} çiz: {d}.', '{t} verilerini {k} olarak göster: {d}.', '{t} için bir {k} hazırla: {d}.', '{t} için {k} yap: {d}.', '{t} verileriyle {k} oluştur: {d}.', '{t}, {k}: {d}.', '{t} verilerini {k} ile göster: {d}.'] if topic else ['{k}: {d}.', '{k} çiz: {d}.', 'Şunları {k} ile göster: {d}.', '{k} yap: {d}.', 'Bu veriler için {k} hazırla: {d}.', '{k} oluştur: {d}.', 'Bunları {k} olarak göster: {d}.', '{d} için {k} çiz.']
    return finish(rng, lang, rng.choice(patterns).format(k=kind,t=topic,d=data), 'transform', 'chart')

def design(rng, lang):
    tone = rng.choice(tuple(SUBJECTS[lang]))
    subject = tag('t', rng.choice(SUBJECTS[lang][tone].split('|')))
    thing = rng.choice(THINGS[lang].split('|'))
    override = rng.random() < .1
    if override:
        tone = rng.choice(tuple(TONES[lang]))
    if lang == 'en':
        patterns = ['Design a {k} for {t}.', 'Make a {k} for my {t}.', '{k}: {t}.', 'Create a {k} for the {t}.', 'I need a {k} for our {t}.', 'Please make a {k} for {t}.', 'Prepare a {k} for {t}.', 'Can you design a {k} for {t}?', 'Make me a {k} about {t}.', 'Create a {k} announcing {t}.']
        text = rng.choice(patterns).format(k=thing,t=subject)
        if override: text = text.rstrip('.!?') + ', using ' + TONES[lang][tone] + '.'
    else:
        patterns = ['{t} için bir {k} tasarla.', '{t} için {k} yap.', '{t} için {k} hazırla.', '{t} için {k} hazırlar mısın?', '{t} için bir {k} oluştur.', '{t} için {k} tasarlar mısın?', '{t} için bana bir {k} yap.', '{t} konulu {k} hazırla.', '{k}: {t}.', '{t} için {k} istiyorum.']
        text = rng.choice(patterns).format(k=thing,t=subject)
        if override: text = text.rstrip('.!?') + ', ' + TONES[lang][tone] + ' olsun.'
    return finish(rng, lang, text, 'write', 'design', tone)

def convert(rng, lang):
    source, target = rng.choice(UNITS[lang])
    num = tag('v', number(rng, lang)); a = tag('l', source); b = tag('l', target)
    if lang == 'en':
        patterns = ['{n} {a} to {b}.', 'Convert {n} {a} to {b}.', 'How many {b} is {n} {a}?', 'Change {n} {a} into {b}.', 'Express {n} {a} in {b}.', 'What is {n} {a} in {b}?', '{n} {a} in {b}, please.', 'Please convert {n} {a} to {b}.', 'Turn {n} {a} into {b}.', 'Convert from {n} {a} to {b}.']
    else:
        patterns = ['{n} {a} kaç {b}?', '{n} {a} kaç {b} eder?', '{n} {a} değerini {b} olarak çevir.', '{n} {a} değerini {b} cinsinden göster.', '{n} {a} için {b} karşılığı nedir?', '{n} {a} ile kaç {b} olur?', '{n} {a} miktarını {b} birimine çevir.', '{n} {a} değerini {b} birimine dönüştür.', '{n} {a}, {b} olarak nedir?', '{n} {a} değerini {b} cinsine dönüştür.']
    return finish(rng, lang, rng.choice(patterns).format(n=num,a=a,b=b), 'math', 'convert')

def timer(rng, lang):
    units = ('seconds','minutes','hours','sec','min','hr') if lang == 'en' else ('saniye','dakika','saat','sn','dk')
    def part():
        return tag('v', str(rng.randint(1, 9999))) + ' ' + tag('l', rng.choice(units))
    duration = part()
    if rng.random() < .2:
        duration += ' ' + part()
    if lang == 'en':
        patterns = ['Set a timer for {d}.', 'Timer: {d}.', 'Countdown {d}.', '{d} timer.', 'Start a timer for {d}.', 'Please set a {d} timer.', 'Count down {d}.', 'Start a {d} countdown.', 'Set the timer to {d}.', 'Time {d} for me.']
    else:
        patterns = ['{d} zamanlayıcı kur.', '{d} geri say.', 'Zamanlayıcı: {d}.', '{d} için zamanlayıcı başlat.', '{d} süre tut.', '{d} sayaç başlat.', '{d} için geri sayım başlat.', 'Zamanlayıcıyı {d} olarak ayarla.', 'Bana {d} zamanlayıcı kur.', '{d} boyunca süre tut.']
    return finish(rng, lang, rng.choice(patterns).format(d=duration), 'other', 'timer')

def reply_text(example, lang):
    text = example['user']
    parts = [(text[a:b], kind) for a,b,kind in example['spans']]
    topic = next((s for s,k in parts if k == 'topic'), None)
    decision = example['decision']
    if decision == 'design':
        words = THINGS[lang].split('|')
        folded = text.lower().translate(ASCII)
        thing = next((w for w in words if re.search(r'(?<!\w)' + re.escape(w.translate(ASCII)) + r'(?!\w)', folded)), 'poster')
        return f'{thing.capitalize()}: {topic}.'
    if decision == 'chart':
        vals = [text[a:b] + (text[b:b+1] if kind == 'value' and text[b:b+1] in ('%', '$', '₺') else '')
                for a,b,kind in example['spans'] if kind in ('label', 'value')]
        if any(k == 'label' for _,k in parts):
            data = ', '.join(' '.join(vals[i:i+2]) for i in range(0,len(vals),2))
        else:
            data = ', '.join(vals)
        kinds = ('bar chart','column chart','line chart','pie chart','donut chart','chart','graph','plot') if lang == 'en' else ('sütun grafiği','çubuk grafiği','çizgi grafiği','pasta grafiği','halka grafiği','grafik')
        folded = text.lower().translate(ASCII)
        kind = next((k for k in kinds if k.translate(ASCII) in folded), 'chart' if lang == 'en' else 'grafik')
        return kind.capitalize() + ((' of ' if lang == 'en' else ', ') + topic if topic else '') + ': ' + data + '.'
    if decision == 'convert':
        value = next(s for s,k in parts if k == 'value')
        labels = [s for s,k in parts if k == 'label']
        first_value = next(i for i,(_,_,k) in enumerate(example['spans']) if k == 'value')
        if first_value > 0: labels.reverse()
        return (f'Converter: {value} {labels[0]} to {labels[1]}.' if lang == 'en' else f'Dönüştürücü: {value} {labels[0]}, {labels[1]}.')
    if decision == 'timer':
        return ('Timer: ' if lang == 'en' else 'Zamanlayıcı: ') + ' '.join(s for s,_ in parts) + '.'
    return ''

def examples(rng, lang, count):
    if lang not in ('en','tr') or count < 0:
        raise ValueError('expected en or tr and a nonnegative count')
    makers = (chart, design, convert, timer)
    order = [makers[i % len(makers)] for i in range(count)]
    rng.shuffle(order)
    return [maker(rng, lang) for maker in order]

def negatives(rng, lang, count):
    if lang not in ('en','tr') or count < 0:
        raise ValueError('expected en or tr and a nonnegative count')
    if lang == 'en':
        templates = [('fact','What is a {thing} used for?'),('explain','How does a {thing} work?'),('howto','How do I read a {thing}?'),('chat','My {thing} got damaged in the rain.'),('advice','Should I learn more about the {thing}?'),('fact','Where did the {thing} originate?'),('explain','Why is the {thing} useful?'),('howto','How can I understand a {thing}?'),('chat','I saw a {thing} yesterday.'),('advice','Is a {thing} useful at school?'),('chat','I ran {n} km this morning.'),('advice','Is {n} minutes of walking enough?'),('fact','How long should I boil an egg?'),('fact','Who designed the Eiffel Tower?'),('math','What is {n} plus {m}?')]
        things = ('pie chart','bar chart','line chart','poster','timer','flyer','banner','design','invitation','graph')
    else:
        templates = [('fact','{thing} ne işe yarar?'),('explain','{thing} nasıl çalışır?'),('howto','{thing} nasıl okunur?'),('chat','{thing} yağmurda yırtıldı.'),('advice','{thing} hakkında daha çok şey öğrenmeli miyim?'),('fact','{thing} ilk nerede ortaya çıktı?'),('explain','{thing} neden kullanılır?'),('howto','{thing} nasıl anlaşılır?'),('chat','Dün bir {thing} gördüm.'),('advice','Okulda {thing} kullanışlı mı?'),('chat','Bugün {n} km koştum.'),('advice','{n} dakika yürümek yeterli mi?'),('fact','Yumurta kaç dakika haşlanır?'),('fact','Eyfel Kulesi’ni kim tasarladı?'),('math','{n} ile {m} toplamı kaç?')]
        things = ('pasta grafiği','sütun grafiği','çizgi grafiği','afiş','zamanlayıcı','el ilanı','pankart','tasarım','davetiye','grafik')
    result = []
    for _ in range(count):
        intent, pattern = rng.choice(templates)
        text = pattern.format(thing=rng.choice(things), n=rng.randint(1,9999), m=rng.randint(1,9999))
        result.append(finish(rng, lang, text, intent, 'answer'))
    return result
