"""Seeded calculator, output-language and conversation-memory dialogues."""

import re
from fractions import Fraction

# ECMAScript whitespace (not Python's broader Unicode \s).
_WS = r'[\t-\r    -     　﻿]'
_SPACE = re.compile(_WS + '+')
_STRIP = re.compile('^' + _WS + '+|' + _WS + r'+\Z')
_PREFIX = re.compile(r'^(?:/calc|calculate|hesapla)' + _WS + '+', re.I | re.ASCII)
_SUFFIX = re.compile(r'[=?]' + _WS + r'*\Z')
_OPERATOR = re.compile(r'[+*/×÷−-]')
_EXPRESSION = re.compile(r'(?:[0-9.,+*/×÷−()-]|' + _WS + ')+')
_ADJACENT = re.compile(r'[0-9]' + _WS + '+[0-9]')
_TOKEN = re.compile(r'[0-9]+(?:\.[0-9]+)?|[()+*/-]')
_SYMBOLS = str.maketrans('×÷−,', '*/-.')
ZERO = {'en': 'Division by zero is undefined.', 'tr': 'Sıfıra bölme tanımsızdır.'}


def decimal(value, lang):
    n, d = value.as_integer_ratio()
    sign = '-' if n < 0 else ''
    n = abs(n)
    whole, remainder = divmod(n, d)
    if not remainder:
        return f'{sign}{whole}'
    digits = []
    while remainder and len(digits) < 12:
        digit, remainder = divmod(remainder * 10, d)
        digits.append(str(digit))
    if remainder:
        return f'{sign}{n}/{d}'
    separator = ',' if lang == 'tr' else '.'
    return f'{sign}{whole}{separator}{"".join(digits)}'


def calculate(message, lang):
    """Return the web calculator's text, or None when it does not intercept."""
    expr = _STRIP.sub('', message)
    expr, explicit = _PREFIX.subn('', expr, count=1)
    expr = _STRIP.sub('', _SUFFIX.sub('', expr))
    if not expr or len(expr) > 120 or (not explicit and not _OPERATOR.search(expr)):
        return None
    if not _EXPRESSION.fullmatch(expr) or (lang != 'tr' and ',' in expr) or _ADJACENT.search(expr):
        return None
    compact = _SPACE.sub('', expr).translate(_SYMBOLS)
    tokens = _TOKEN.findall(compact)
    if ''.join(tokens) != compact or len(tokens) > 70 or any(len(t) > 21 for t in tokens):
        return None
    cursor = 0

    def peek():
        return tokens[cursor] if cursor < len(tokens) else ''

    def take():
        nonlocal cursor
        token = peek()
        cursor += 1
        return token

    def atom():
        token = take()
        if token in ('+', '-'):
            value = atom()
            return -value if token == '-' else value
        if token == '(':
            value = expression()
            if take() != ')':
                raise ValueError('unmatched parenthesis')
            return value
        return Fraction(token) if token and token[0].isdigit() else _syntax()

    def product():
        value = atom()
        while peek() in ('*', '/'):
            op, operand = take(), atom()
            value = value * operand if op == '*' else value / operand
        return value

    def expression():
        value = product()
        while peek() in ('+', '-'):
            op, operand = take(), product()
            value = value + operand if op == '+' else value - operand
        return value

    try:
        value = expression()
        return decimal(value, lang) if cursor == len(tokens) else None
    except ZeroDivisionError:
        return ZERO['tr' if lang == 'tr' else 'en']
    except ValueError:
        return None


def _syntax():
    raise ValueError('expected number')


# Same order in both languages; Dutch has two common Turkish names.
LANGUAGES = dict(
    en='french spanish german italian russian arabic japanese chinese korean portuguese dutch greek swedish hindi polish persian hebrew latin'.split(),
    tr='fransızca ispanyolca almanca italyanca rusça arapça japonca çince korece portekizce hollandaca yunanca isveççe hintçe lehçe farsça ibranice latince'.split(),
)
NOTICE = {
    'en': 'Franok supports English and Turkish. Choose either language beside the message box.',
    'tr': 'Franok Türkçe ve İngilizceyi destekler. Mesaj kutusunun yanından bu iki dilden birini seçebilirsin.',
}


def arithmetic(rng, lang):
    def number():
        n = str(rng.randrange(1, 1000))
        if rng.random() < .35:
            separator = rng.choice('.,') if lang == 'tr' else '.'
            n += separator + str(rng.randrange(1000)).zfill(rng.randint(1, 3))
        return rng.choice(('-', '−', '+')) + n if rng.random() < .15 else n

    def combine(a, b):
        space = rng.choice(('', ' ', ' '))
        return space.join((a, rng.choice(('+', '-', '−', '*', '×', '/', '÷')), b))

    while True:
        expr = combine(number(), number())
        if rng.random() < .45:
            group = f'({expr})'
            expr = combine(group, number()) if rng.random() < .55 else combine(number(), group)
        if rng.random() < .13:
            expr = combine(f'({expr})', f'({combine(number(), number())})')
        prefix = rng.choice(('', '', '', '/calc ', 'calculate ' if lang == 'en' else 'hesapla '))
        user = prefix + expr + rng.choice(('', '', '=', ' =', '?'))
        reply = calculate(user, lang)
        if reply is not None and reply != ZERO[lang]:
            return user, reply


TOPICS = (
    ('rainbows', 'gökkuşakları'), ('clouds', 'bulutlar'), ('the Moon', 'Ay'), ('migration', 'göç'),
    ('paper', 'kâğıt'), ('honey', 'bal'), ('ocean tides', 'gelgitler'), ('volcanoes', 'yanardağlar'),
    ('rainwater', 'yağmur suyu'), ('pine trees', 'çam ağaçları'), ('bicycles', 'bisikletler'),
    ('wind', 'rüzgâr'), ('compost', 'kompost'), ('lighthouses', 'deniz fenerleri'),
    ('sourdough', 'ekşi maya'), ('planets', 'gezegenler'), ('whales', 'balinalar'), ('train travel', 'tren yolculuğu'),
)
PHRASES = (
    ('The train leaves at noon.', 'Tren öğle vakti kalkıyor.'),
    ('Where is the nearest bus stop?', 'En yakın otobüs durağı nerede?'),
    ('We planted tomatoes last week.', 'Geçen hafta domates ektik.'),
    ('Could we meet tomorrow?', 'Yarın buluşabilir miyiz?'),
    ('There is a bakery across the street.', 'Sokağın karşısında bir fırın var.'),
    ('Leave the window open.', 'Pencereyi açık bırak.'),
    ('I found your keys under the table.', 'Anahtarlarını masanın altında buldum.'),
    ('We waited until the rain stopped.', 'Yağmur dinene kadar bekledik.'),
)
LANGUAGE_PROMPTS = {
    'en': (
        'Reply in {name}.', 'Could you respond in {name}?', 'Can you speak in {name}, please?',
        'Please translate this sentence into {name}: {phrase}', 'Translate the following to {name}: {phrase}',
        'Answer in {name}: How do {topic} form?', 'Can you tell me in {name} about {topic}?',
        'What can you tell me about {topic}? Please answer in {name}.',
        'Write one sentence about {topic} in {name}.', 'Could you say this in {name}: {phrase}',
        'How much do you know about {topic}? Could you reply in {name}?',
        'Please talk in {name} about {topic}.', 'Translate my message into {name} for me: {phrase}',
        'You must answer in {name}: What should a beginner know about {topic}?',
    ),
    'tr': (
        '{name} yanıt verir misin?', '{name} cevap yazar mısın?', 'Lütfen {name} konuş.',
        '{name} yaz: {topic} hakkında ne biliyorsun?', '{name} anlatır mısın, {topic} neden önemli?',
        '{name} çevir lütfen: {phrase}', 'Şunu {name}a çevir: {phrase}',
        '{topic} hakkında ne biliyorsun? {name} yanıtla lütfen.',
        'Bunu {name} söyle: {phrase}', 'Bana {topic} hakkında {name} cevap ver.',
        'Şu cümleyi {name}ya çevirir misin: {phrase}',
        '{name} yazabilir misin, {topic} hakkında kısa bir bilgi istiyorum.',
        'Bu ifadeyi {name} çevirir misin: {phrase}', 'Mümkünse {name} konuşur musun?',
    ),
}


def language(rng, lang):
    index = 0 if lang == 'en' else 1
    pattern = rng.choice(LANGUAGE_PROMPTS[lang])
    name = rng.choice(LANGUAGES[lang])
    if lang == 'tr' and name == 'hollandaca' and rng.random() < .5:
        name = 'flemenkçe'
    name = name.capitalize()
    user = pattern.format(name=name, topic=rng.choice(TOPICS)[index], phrase=rng.choice(PHRASES)[index])
    if rng.random() < .70:
        context = rng.choice(PHRASES)[index]
        user = f'{user} {context}'
    return user[0].upper() + user[1:], NOTICE[lang]


RECALL = (
    (('Elara', 'Deniz', 'Mira', 'Leyla', 'Rana', 'Sibel', 'Tuna', 'Eren', 'Ada', 'Cem', 'Selin', 'Emre', 'Ezgi', 'Asya', 'Nehir', 'Duru', 'Arda', 'Bora', 'Lara', 'Defne'),
     (('My name is {v}.', 'You can call me {v}.', 'For this chat, please call me {v}.', 'I go by {v}.'), ('What was my name?', 'Do you remember my name?', 'What did I say my name was?'), ('Your name is {v}.', 'You told me your name was {v}.', '{v}.')),
     (('Benim adım {v}.', 'Bana {v} diyebilirsin.', 'Bu sohbette bana {v} de.', 'Adımı söyleyeyim: {v}.'), ('Adım neydi?', 'Adımı hatırlıyor musun?', 'Adımın ne olduğunu söylemiş miydim?'), ('Adın {v}.', 'Adının {v} olduğunu söylemiştin.', '{v}.'))),
    (None,
     (('My locker number is {v}.', 'I use locker {v}.', 'They assigned me locker number {v}.'), ('What was my locker number?', 'Do you remember my locker number?', 'What number did I say was on my locker?'), ('Your locker number is {v}.', 'You said it was {v}.', '{v}.')),
     (('Dolabımın numarası {v}.', 'Bana {v} numaralı dolabı verdiler.', '{v} numaralı dolabı kullanıyorum.'), ('Dolabımın numarası kaçtı?', 'Dolap numaramı hatırlıyor musun?', 'Sana hangi dolap numarasını söylemiştim?'), ('Dolap numaran {v}.', '{v} demiştin.', '{v}.'))),
    (('Bursa', 'Ankara', 'Berlin', 'Oslo', 'Lyon', 'Samsun', 'Bolu', 'Tokyo', 'Adana', 'Kayseri', 'Konya', 'Paris', 'Riga', 'Porto', 'Bodrum', 'Manisa', 'Antalya', 'Van', 'Bergen', 'Tiflis'),
     (('I live in {v}.', 'These days my home is in {v}.', 'The city I live in is {v}.'), ('Where did I say I live?', 'What was my city again?', 'Do you remember the city I live in?'), ('You live in {v}.', 'You told me you live in {v}.', '{v}.')),
     (('Yaşadığım şehir {v}.', 'Benim şehrim {v}.', 'Şu an yaşadığım yer {v}.'), ('Hangi şehirde yaşadığımı söylemiştim?', 'Yaşadığım şehir neydi?', 'Şehrimi hatırlıyor musun?'), ('Yaşadığın şehir {v}.', 'Şehrinin {v} olduğunu söylemiştin.', '{v}.'))),
    ((('basil', 'roses', 'lavender', 'mint', 'rosemary', 'violets', 'thyme', 'orchids', 'tulips', 'jasmine', 'sage', 'daisies'), ('fesleğen', 'gül', 'lavanta', 'nane', 'biberiye', 'menekşe', 'kekik', 'orkide', 'lale', 'yasemin', 'adaçayı', 'papatya'))),
)
FAVOURITE = (
    (('My favourite plant is {v}.', 'Of all plants I like {v} best.', 'I always pick {v} as my favourite plant.'), ('What was my favourite plant?', 'Do you remember my favourite plant?', 'Which plant did I say I liked best?'), ('Your favourite plant is {v}.', 'You said your favourite was {v}.', '{v}.')),
    (('En sevdiğim bitki {v}.', 'Bitkiler arasında en çok {v} seviyorum.', 'Favori bitkim {v}.'), ('En sevdiğim bitki neydi?', 'Favori bitkimi hatırlıyor musun?', 'En çok hangi bitkiyi sevdiğimi söylemiştim?'), ('En sevdiğin bitki {v}.', 'Favori bitkinin {v} olduğunu söylemiştin.', '{v}.')),
)
FILLERS = {
    'en': (('Does bread freeze well?', 'Yes. Wrap it well first.'), ('How are you today?', 'I’m doing well, thanks.'), ('Where should I leave wet boots?', 'A tray by the door works well.'), ('Why is the sky blue?', 'Air scatters blue light more strongly.'), ('What goes well with toast?', 'Try jam or sliced avocado.'), ('Is tomorrow a weekday?', 'That depends on today’s date.'), ('Can I water plants at night?', 'Yes, but morning watering is usually better.'), ('Thanks for the help.', 'You’re welcome.'), ('What does a compass show?', 'It shows direction.'), ('Should I pack a scarf?', 'If you expect cold wind, bring one.')),
    'tr': (('Ekmek dondurulur mu?', 'Evet. Önce iyice sar.'), ('Bugün nasılsın?', 'İyiyim, teşekkür ederim.'), ('Islak botları nereye koyayım?', 'Kapının yanında bir tepsi iş görür.'), ('Gökyüzü neden mavi?', 'Hava mavi ışığı daha çok saçar.'), ('Tostun yanına ne gider?', 'Reçel veya dilimlenmiş avokado deneyebilirsin.'), ('Yarın hafta içi mi?', 'Bu, bugünün tarihine bağlı.'), ('Bitkileri gece sulayabilir miyim?', 'Evet, ama sabah sulamak genellikle daha iyi.'), ('Yardım için teşekkürler.', 'Rica ederim.'), ('Pusula neyi gösterir?', 'Yönü gösterir.'), ('Atkı almalı mıyım?', 'Soğuk rüzgâr bekliyorsan yanında olsun.')),
}
ACK = {
    'en': ('Got it.', 'I’ll keep that in mind.', 'Thanks for telling me.', 'I’ve got that for this chat.'),
    'tr': ('Anladım.', 'Aklımda tutarım.', 'Söylediğin için teşekkür ederim.', 'Bu sohbet için not ettim.'),
}


def recall(rng, lang):
    index = 0 if lang == 'en' else 1
    family = rng.randrange(4)
    if family == 3:
        values, patterns = RECALL[3][index], FAVOURITE[index]
    else:
        values, *bilingual = RECALL[family]
        patterns = bilingual[index]
    value = rng.choice(values) if values else str(rng.randrange(100, 100_000))
    opening, question, answer = (rng.choice(group).format(v=value) for group in patterns)
    middle = rng.sample(FILLERS[lang], rng.randint(1, 3))
    return (opening, rng.choice(ACK[lang]), *(text for pair in middle for text in pair), question, answer)


ASCII_TR = str.maketrans('çğıöşüâîûÇĞİÖŞÜÂÎÛ', 'cgiosuaiuCGIOSUAIU')


def marked(template, lang, rng, **fields):
    user, spans = '', []
    for i, part in enumerate(re.split(r'\{(\w+)\}', template)):
        if i % 2 == 0:
            user += part
        else:
            value, label = fields[part]
            if label:
                spans.append((len(user), len(user) + len(value), label))
            user += value
    if lang == 'tr' and rng.random() < .22:
        user = user.translate(ASCII_TR)
    return user, tuple(spans)


CHART_SETS = (
    ('January|February|March|April|May|June|July|August|September|October|November|December', 'Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık', 'monthly sales', 'aylık satışlar'),
    ('tea|coffee|juice|water|hot chocolate|lemonade|milk|iced tea|sparkling water', 'çay|kahve|meyve suyu|su|sıcak çikolata|limonata|süt|soğuk çay|soda', 'drink orders', 'içecek siparişleri'),
    ('rent|food|transport|books|electricity|water|repairs|phone bill|school fees', 'kira|yemek|ulaşım|kitap|elektrik|su|tamir|telefon faturası|okul masrafı', 'household expenses', 'ev masrafları'),
    ('apples|pears|green grapes|figs|cherries|plums|oranges|lemons|peaches', 'elma|armut|yeşil üzüm|incir|kiraz|erik|portakal|limon|şeftali', 'market stock', 'pazar stoku'),
)
CHART_PATTERNS = {
    'en': ('Bar chart: {items}', 'Draw a pie chart of {items}.', 'Plot {title}: {items}.', 'Make a table from {items}.', 'Graph the following numbers for {title}:\n{items}', '{items}. Can you make a chart?', 'Make a bar chart titled {title} with {items}.', 'Turn this into a table: {items}'),
    'tr': ('{items} için grafik çiz.', '{items} tablo yap.', 'Çubuk grafik: {items}', '{title} için tablo oluştur: {items}.', '{title} pasta grafiği:\n{items}', '{items}. Bunları grafiğe döker misin?', '{title} başlıklı bir grafik çiz: {items}.', 'Şu verileri tabloya aktar: {items}'),
}


def chart(rng, lang):
    i = int(lang == 'tr')
    group = rng.choice(CHART_SETS)
    items = rng.sample(group[i].split('|'), rng.randint(2, 8))
    fields = {'title': (group[i + 2], 'topic')}
    pair_sep, item_sep = rng.choice((' ', ': ', '=', ' = ')), rng.choice((', ', '; ', '\n', ' '))
    parts = []
    unit = rng.choice(('', '', '', '%', ' TL', ' adet') if i else ('', '', '', '%', ' USD', ' units'))
    for j, item in enumerate(items):
        fields[f'item{j}'] = item, 'label'
        n = rng.randrange(1, 200)
        style = rng.randrange(8)
        if style == 0:
            value = format(n * 53, ',').replace(',', '.' if i else ',')
        elif style <= 3:
            sep = ',' if i else '.'
            value = f'{n}{sep}{rng.randrange(10, 100)}'
        else:
            value = str(n)
        if rng.random() < .08:
            value = rng.choice(('-', '−')) + value
        fields[f'n{j}'] = value, 'value'
        parts.append(f'{{item{j}}}{pair_sep}{{n{j}}}{unit}')
    last_sep = rng.choice((item_sep, item_sep, ' ve ' if i else ' and '))
    joined = item_sep.join(parts[:-1]) + last_sep + parts[-1]
    user, spans = marked(rng.choice(CHART_PATTERNS[lang]).replace('{items}', joined), lang, rng, **fields)
    reply = rng.choice(('Here is the chart.', 'I plotted the values you supplied.', 'Here are the values in order.') if not i else ('Grafik hazır.', 'Verdiğin değerleri bir araya getirdim.', 'İstediğin veriler hazır.'))
    return (user, reply), spans


# Cue order breaks ties when multiple moods have the same number of cues.
TONE_WORDS = {
    'warm': ('fire sunset autumn coffee bakery hearth bonfire amber honey cinnamon ginger saffron flame ember copper gold orange summer candle toast caramel pumpkin brick harvest maple spice oven campfire chili cocoa apricot peach desert dawn sunshine roasted fireplace wool pottery terracotta marmalade', 'ateş günbatımı sonbahar kahve fırın ocak şenlik kehribar bal tarçın zencefil safran alev köz bakır altın turuncu yaz mum tost karamel balkabağı tuğla hasat akçaağaç baharat soba kampateşi biber kakao kayısı şeftali çöl şafak güneş kavrulmuş şömine yün çömlek kiremit reçel'),
    'cool': ('ocean ice winter sky rain snow glacier frost arctic polar sea wave waves marine coast coastal surfing aquarium lake sail sailing river mist fog cloud clouds windy breeze waterfall ski skier skiing whale dolphin seafront iceberg hail sleet snowflake water blue diving', 'okyanus buz kış gökyüzü yağmur kar buzul ayaz kutup kuzey deniz dalga dalgalar kıyı sahil sörf akvaryum göl yelken yelkenli nehir sis pus bulut bulutlar rüzgâr meltem şelale kayak kayakçı karda balina yunus kumsal buzdağı dolu tipi karaltı su mavi dalış'),
    'earth': ('forest garden farm mountain wood meadow moss soil clay oak pine cedar canvas trail valley field orchard vineyard roots leaves bark stone rock sand dunes canyon geology fossil wildlife camping hiking compost fern mushroom woodland timber bamboo gravel prairie pasture', 'orman bahçe çiftlik dağ ahşap çayır yosun toprak kil meşe çam sedir bez patika vadi tarla meyvelik bağ kök yaprak kabuk taş kaya kum kumul kanyon jeoloji fosil doğa kamp yürüyüş kompost eğrelti mantar koru kereste bambu çakıl bozkır mera'),
    'night': ('jazz stars midnight cinema space moon lunar galaxy astronomy opera film noir eclipse comet meteor telescope planet saturn mars venus cosmos orbit observatory night evening starlight constellation theatre theater concert afterdark neon twilight dusk vampire shadow nightlife silhouette lantern', 'caz yıldız geceyarısı sinema uzay ay ayışığı galaksi astronomi opera film noir tutulma kuyrukluyıldız meteor teleskop gezegen satürn mars venüs kozmos yörünge gözlemevi gece akşam yıldızışığı takımyıldız tiyatro sahne konser karanlık neon alacakaranlık günsonu vampir gölge gecehayatı siluet fener gececi'),
    'vivid': ('festival carnival kids party sale sport sports games race marathon dance disco parade fair circus arcade skateboard football basketball volleyball tennis racing roller confetti birthday playground market pop punk rock cycling running contest competition tournament superhero fireworks cheer soccer fun celebration', 'festival karnaval çocuk parti indirim spor sporlar oyun yarış maraton dans disko geçit panayır sirk atari kaykay futbol basketbol voleybol tenis yarışma paten konfeti doğumgünü park pazar pop punk rock bisiklet koşu müsabaka turnuva süperkahraman havaifişek tezahürat halısaha şampiyona lunapark eğlence kutlama'),
    'soft': ('wedding baby spa spring tea lavender silk linen cotton pastel floral flower flowers rose roses petals bloom bouquet ballet nursery lullaby yoga meditation quiet calm nap bedtime comfort satin lace pearl cream milk vanilla stationery watercolor watercolour harmony pink blossom', 'düğün bebek spa bahar çay lavanta ipek keten pamuk pastel çiçek çiçekler gül güller tomurcuk çiçekli buket bale kreş ninni yoga meditasyon sessiz sakin uyku yatma rahatlık saten dantel inci krem süt vanilya kırtasiye suluboya akvarel uyum pembe papatya'),
}
TONE_CUES = {lang: {tone: frozenset(words[i].lower().translate(ASCII_TR).split()) for tone, words in TONE_WORDS.items()}
             for i, lang in enumerate(('en', 'tr'))}


def design_tone(subject, lang):
    words = set(re.findall(r'[^\W\d_]+', subject.replace('İ', 'i').lower().translate(ASCII_TR)))
    scores = {name: len(words & cues) for name, cues in TONE_CUES[lang].items()}
    tone = max(scores, key=scores.get)
    return tone if scores[tone] else None


SUBJECTS = (
    'a jazz night|bir caz gecesi', 'a sunset picnic|günbatımı pikniği', 'a coffee tasting|kahve tadımı',
    'an autumn bakery opening|sonbahar fırın açılışı', 'a campfire cookout|ateş başında yemek',
    'an ocean cleanup|deniz temizliği etkinliği', 'a winter swim|kış yüzme etkinliği', 'a ski lesson|kayak dersi',
    'a river science fair|nehir araştırmaları şenliği', 'a forest walk|orman yürüyüşü',
    'a community garden|mahalle bahçesi', 'a mountain hike|dağ gezisi', 'a wood carving class|ahşap oyma dersi',
    'a midnight film screening|geceyarısı film gösterimi', 'a space exhibit|uzay sergisi', 'a telescope workshop|teleskop atölyesi',
    'a school carnival|okul karnavalı', 'a tennis tournament|tenis turnuvası', 'a spring festival|bahar festivali',
    'a birthday party for Elif|Elif için doğumgünü partisi', 'a wedding reception|düğün yemeği',
    'a baby shower|bebek kutlaması', 'a lavender spa opening|lavanta spa açılışı', 'a tea gathering|çay buluşması',
    'a book exchange|kitap takası', 'a school reunion|okul buluşması', 'a science lecture|bilim söyleşisi',
    'a train excursion|tren gezisi', 'a stationery store|kırtasiye dükkânı', 'a language workshop|dil atölyesi',
    'Deniz’s graduation|Deniz’in mezuniyeti', 'Mira’s recital|Mira’nın dinletisi', 'a pottery exhibit|çömlek sergisi',
    'a bread-making class|ekmek yapımı dersi', 'a heritage tour|kültür gezisi', 'a robot club|robot kulübü',
)
DESIGN_TYPES = (('poster', 'afiş'), ('card', 'kart'), ('banner', 'pankart'), ('flyer', 'el ilanı'),
                ('invitation', 'davetiye'), ('cover', 'kapak'), ('badge', 'rozet'))
DESIGN_PATTERNS = {
    'en': ('Design a {item} for {topic}.', 'Make a {item} for {topic}.', 'Can you create a {item} about {topic}?',
           'I need a {item} for {topic}.', 'Please make a {item} for {topic}.', 'For {topic}, design a {item}.',
           'Create a {item} featuring {topic}.', '{item} design request: {topic}.'),
    'tr': ('{topic} için {item} tasarla.', '{topic} için bir {item} yap.', '{topic} hakkında {item} hazırlar mısın?',
           '{topic} için {item} istiyorum.', 'Bir {item} tasarla: {topic}.', '{topic} konulu bir {item} hazırla.',
           'Lütfen {topic} için bir {item} oluştur.', '{item} tasarımı: {topic}.'),
}
DESIGN_CONTEXT = (('', ''), (' on Friday', ' cuma günü'), (' in May', ' mayıs ayında'), (' this weekend', ' bu hafta sonu'),
                  (' at the library', ' kütüphanede'), (' at school', ' okulda'), (' at the town hall', ' belediye binasında'),
                  (' in Ankara', ' Ankara’da'), (' in Bursa', ' Bursa’da'), (' near the station', ' istasyon yakınında'),
                  (' at the neighbourhood centre', ' mahalle merkezinde'), (' for our club', ' kulübümüz için'))


def design(rng, lang):
    i = int(lang == 'tr')
    topic = rng.choice(SUBJECTS).split('|')[i] + rng.choice(DESIGN_CONTEXT)[i]
    item = rng.choice(DESIGN_TYPES)[i]
    pattern = rng.choice(DESIGN_PATTERNS[lang])
    if not i and item == 'invitation':
        pattern = pattern.replace(' a {item}', ' an {item}')
    user, spans = marked(pattern, lang, rng, topic=(topic, 'topic'), item=(item, None))
    reply = f'{item.capitalize()} hazır.' if i else f'Here is the {item} for {topic}.'
    return (user, reply), spans


# English name, Turkish name, symbol, factor to the base unit.
UNITS = (
    (('kilometer', 'kilometre', 'km', 1000), ('mile', 'mil', 'mi', 1609.344), ('meter', 'metre', 'm', 1), ('inch', 'inç', 'in', .0254), ('centimeter', 'santimetre', 'cm', .01), ('foot', 'fit', 'ft', .3048)),
    (('kilogram', 'kilogram', 'kg', 1), ('pound', 'libre', 'lb', .45359237), ('gram', 'gram', 'g', .001), ('ounce', 'ons', 'oz', .028349523125)),
    (('Celsius', 'Santigrat', 'C', None), ('Fahrenheit', 'Fahrenheit', 'F', None), ('kelvin', 'kelvin', 'K', None)),
    (('hour', 'saat', 'h', 3600), ('minute', 'dakika', 'min', 60), ('second', 'saniye', 's', 1), ('day', 'gün', 'd', 86400)),
    (('liter', 'litre', 'L', 1), ('milliliter', 'mililitre', 'mL', .001), ('gallon', 'galon', 'gal', 3.785411784), ('cup', 'fincan', 'cup', .2365882365)),
    (('square meter', 'metrekare', 'm²', 1), ('hectare', 'hektar', 'ha', 10000), ('acre', 'akre', 'ac', 4046.8564224), ('square foot', 'fit kare', 'ft²', .09290304)),
    (('kilometers per hour', 'saatte kilometre', 'km/h', 1 / 3.6), ('miles per hour', 'saatte mil', 'mph', .44704), ('meters per second', 'metre bölü saniye', 'm/s', 1)),
    (('kilobyte', 'kilobayt', 'KB', 1000), ('megabyte', 'megabayt', 'MB', 1000000), ('gigabyte', 'gigabayt', 'GB', 1000000000), ('byte', 'bayt', 'B', 1)),
)
CONVERT_PATTERNS = {
    'en': ('{n} {source} to {target}', 'Convert {n} {source} to {target}.', 'How many {target} is {n} {source}?',
           '{n} {source} in {target}?', 'Change {n} {source} into {target}, please.', 'Express {n} {source} in {target}.'),
    'tr': ('{n} {source} kaç {target}?', '{n} {source} değerini {target} cinsinden yaz.',
           '{n} {source} değerini {target} birimine çevir.', '{n} {source} kaç {target} eder?',
           '{target} cinsinden {n} {source} ne kadar?', '{n} {source} → {target}'),
}


def number_text(n, lang):
    text = format(n, '.8g')
    return text.replace('.', ',') if lang == 'tr' else text


def plural(unit):
    if ' per ' in unit or unit in ('Celsius', 'Fahrenheit'):
        return unit
    return {'foot': 'feet', 'square foot': 'square feet', 'inch': 'inches'}.get(unit, unit + 's')


def convert(rng, lang):
    i = int(lang == 'tr')
    source, target = rng.sample(rng.choice(UNITS), 2)
    n = rng.randrange(2, 1000) / rng.choice((1, 1, 10, 100))
    if source[3] is None:
        if source[2] != 'K' and rng.random() < .2:
            n = -n
        celsius = {'C': n, 'F': (n - 32) * 5 / 9, 'K': n - 273.15}[source[2]]
        answer = {'C': celsius, 'F': celsius * 9 / 5 + 32, 'K': celsius + 273.15}[target[2]]
    else:
        answer = n * source[3] / target[3]

    def unit_text(unit, quantity):
        if rng.random() < .50:
            return unit[2]
        return unit[i] if i or quantity == 1 else plural(unit[i])

    user, spans = marked(rng.choice(CONVERT_PATTERNS[lang]), lang, rng, n=(number_text(n, lang), 'value'),
                         source=(unit_text(source, n), 'label'), target=(unit_text(target, answer), 'label'))
    return (user, f'{number_text(answer, lang)} {target[2]}'), spans


TIMER_PATTERNS = {
    'en': ('Set a timer for {n} {unit}.', 'Start a {n}-{singular} countdown.', 'Please set a {n}-{singular} timer.',
           '{n} {unit} countdown, please.', 'Can you run a timer for {n} {unit}?', 'Start counting down from {n} {unit}.'),
    'tr': ('{n} {unit}{suffix} sayaç kur.', 'Geri sayım {n} {unit}.', 'Lütfen {n} {unit}{suffix} zamanlayıcı başlat.',
           '{n} {unit} için sayaç ayarlar mısın?', '{n} {unit} geri sayım başlat.', 'Bana {n} {unit}{suffix} bir sayaç kur.'),
}


def timer(rng, lang):
    i = int(lang == 'tr')
    n = rng.randrange(1, 601)
    unit = rng.choice(UNITS[3][:3])[i]
    units = unit if i or n == 1 else plural(unit)
    suffix = 'lık' if unit == 'dakika' else 'lik'
    user, spans = marked(rng.choice(TIMER_PATTERNS[lang]), lang, rng, n=(str(n), 'value'), unit=(units, 'label'),
                         singular=(unit, 'label'), suffix=(suffix, None))
    reply = f'{n} {unit} için sayaç başladı.' if i else f'Timer set for {n} {units}.'
    return (user, reply), spans


NEGATIVES = {
    'en': (('What is a bar chart with {n} bars?', 'It shows one bar for each category.'),
           ('I waited {n} minutes for the bus.', 'That sounds like a long wait.'),
           ('The timer stopped at {n} seconds. Why might it beep?', 'Many timers beep when they finish.'),
           ('Who designed the Eiffel Tower?', 'Gustave Eiffel’s company designed and built it.'),
           ('Why does the line chart show {n} blank cells?', 'Some values may have been omitted.'),
           ('What does convert mean in this guide with {n} examples?', 'It means to change from one form to another.'),
           ('They sold {n} posters with the old design.', 'The old design must have found an audience.'),
           ('There are {n} minutes left in the film.', 'Then the story is close to the end.')),
    'tr': (('{n} çubuklu grafik nedir?', 'Her kategori için bir çubuk gösteren grafiktir.'),
           ('Otobüs için {n} dakika bekledim.', 'Uzun bir bekleyiş olmuş.'),
           ('Sayaç {n} saniyede durdu. Neden ötmüş olabilir?', 'Bazı sayaçlar sona erince öter.'),
           ('Grafik tasarım nedir?', 'Bir mesajı görsel öğelerle anlatma işidir.'),
           ('Grafikte neden {n} boş hücre var?', 'Bazı değerler eksik olabilir.'),
           ('{n} örnekli metinde dönüştürmek ne demek?', 'Bir şeyi başka bir biçime getirmek demek.'),
           ('Eski tasarımla {n} afiş sattık.', 'Eski tasarım ilgi görmüş.'),
           ('Filmin bitmesine {n} dakika var.', 'O zaman hikâyenin sonu yaklaşıyor.')),
}


def negative(rng, lang):
    template, reply = rng.choice(NEGATIVES[lang])
    user, spans = marked(template, lang, rng, n=(str(rng.randrange(1, 601)), None))
    return (user, reply), spans


# More ways people phrase the same requests, in the placeholder grammar of the tables above.
CHART_PATTERNS['en'] += (
    'Chart: {items}', 'chart {items}', 'Line chart of {title}: {items}', 'Show {items} as a chart.', 'Can you chart {title}? {items}',
    'Plot these: {items}', 'Draw a graph: {items}', 'Column chart for {title}: {items}', 'Pie chart: {items}', 'Visualise {title}: {items}',
    'I want a chart of {title}. {items}', 'Compare {items} in a bar chart.', 'make a graph of {items}', 'Donut chart, {title}: {items}',
    '{title}\n{items}\nChart this.', 'Show me a bar graph with {items}')
CHART_PATTERNS['tr'] += (
    'Grafik: {items}', 'grafik yap: {items}', '{title} çizgi grafiği: {items}', '{items} verilerini grafikle göster.',
    'Şunları grafiğe dök: {items}', 'Sütun grafiği çiz: {items}', 'Pasta grafiği: {items}', '{title} için sütun grafiği: {items}',
    '{title} grafiğini çizer misin? {items}', 'Bu sayıları görselleştir: {items}', '{items} değerlerini çubuk grafikte karşılaştır.',
    '{title}\n{items}\nBunu grafik yap.', 'Bana {title} grafiği lazım: {items}', 'Halka grafik, {title}: {items}',
    'şunun grafiğini çiz: {items}', '{items} için bir çizgi grafik hazırla.')
DESIGN_PATTERNS['en'] += (
    '{item} for {topic}', 'Design me a {item} for {topic}', 'I want a {item} about {topic}.', 'Could you design a {item} for {topic}?',
    'Draw a {item} for {topic}.', 'Make me a {item}: {topic}', 'A {item} for {topic}, please.', 'Put together a {item} announcing {topic}.',
    'We need a {item} for {topic}.', 'Design: {item}, {topic}', 'create a {item} for {topic}', 'Can I get a {item} for {topic}?')
DESIGN_PATTERNS['tr'] += (
    '{topic} için {item}', 'Bana {topic} için bir {item} tasarla.', '{topic} için {item} hazırlar mısın?', '{item}: {topic}',
    '{topic} için güzel bir {item} lazım.', '{topic} duyurusu için {item} yap.', 'Bir {item} hazırla, konu {topic}.',
    '{topic} için {item} çiz.', '{topic} temalı bir {item} tasarla.', 'bize {topic} için {item} gerek',
    '{topic} için bir {item} tasarlar mısın?', '{topic} için {item} yapar mısın')
CONVERT_PATTERNS['en'] += (
    'what is {n} {source} in {target}', '{n} {source} = ? {target}', '{n} {source} equals how many {target}?',
    'convert {n} {source} into {target}', '{n} {source} as {target}', 'How much is {n} {source} in {target}?',
    "What's {n} {source} in {target}?", 'Turn {n} {source} into {target}.', '{n} {source} -> {target}')
CONVERT_PATTERNS['tr'] += (
    '{n} {source} kaç {target} yapar?', '{n} {source} {target} olarak ne kadar?', '{n} {source} = kaç {target}',
    '{n} {source} kac {target}', '{n} {source} ne kadar {target} eder?', '{n} {source} {target} cinsinden kaç?',
    'Çevir: {n} {source} → {target}', '{n} {source} karşılığı kaç {target}?', '{n} {source} -> {target}')
TIMER_PATTERNS['en'] += (
    'timer {n} {unit}', '{n} {unit} timer', 'Timer for {n} {unit}', 'Countdown: {n} {unit}', 'set timer {n} {unit}',
    'Count down {n} {unit}.', 'Give me a {n}-{singular} timer.', 'Time {n} {unit} for me.', 'Start a timer: {n} {unit}',
    '{n} {unit} on the clock, please.')
TIMER_PATTERNS['tr'] += (
    'Zamanlayıcı: {n} {unit}', '{n} {unit} zamanlayıcı', '{n} {unit}{suffix} zamanlayıcı kur.', 'zamanlayıcı kur {n} {unit}',
    '{n} {unit} say.', '{n} {unit} sonra haber ver.', 'Sayaç: {n} {unit}', '{n} {unit} geri say.',
    '{n} {unit}{suffix} geri sayım başlat.')

COUNTS = dict(arithmetic=6000, language=4000, recall=6000, chart=6000, design=5000, convert=4000, timer=2000, negative=1500)
GENERATORS = dict(arithmetic=arithmetic, language=language, recall=recall, chart=chart, design=design,
                  convert=convert, timer=timer, negative=negative)


def conversations(rng, lang, counts=COUNTS, accept=lambda turns: True):
    """Generate unique, reproducible dialogues within each family and language."""
    for kind, count in counts.items():
        seen = set()
        generate = GENERATORS[kind]
        for _ in range(max(200, 60 * count)):
            if len(seen) == count:
                break
            result = generate(rng, lang)
            turns, spans = (result, ()) if kind in ('arithmetic', 'language', 'recall') else result
            key = turns[:-1]
            if key not in seen and accept(turns):
                seen.add(key)
                yield kind, turns, spans
        else:
            if len(seen) < count:
                raise ValueError(f'{lang}/{kind}: generated {len(seen)} unique clean dialogues, needed {count}')
