"""Bilingual weak labels for the Plan heads, in spec order."""

import re

from .synth import LANGUAGES, calculate

HEADS = ('intent', 'decision', 'format', 'length', 'tone')
CLASSES = (
    ('chat', 'identity', 'fact', 'explain', 'howto', 'math', 'code', 'write', 'transform', 'advice', 'recall', 'other'),
    ('answer', 'compute', 'recall', 'clarify', 'decline', 'language', 'chart', 'design', 'convert', 'timer'),
    ('line', 'paragraph', 'steps', 'list', 'code', 'value'),
    ('brief', 'short', 'medium', 'long'),
    ('warm', 'cool', 'earth', 'night', 'vivid', 'soft'),
)
INTENT, DECISION, FORMAT, LENGTH, TONE = ({name: i for i, name in enumerate(names)} for names in CLASSES)
PICK = {name: i for i, name in enumerate(('none', 'label', 'value', 'topic'))}
UNKNOWN = 255
RULE_VERSION = 2

_TR_ASCII = str.maketrans('çğıöşüâîû', 'cgiosuaiu')


def fold(text, lang):
    text = text.replace('’', "'").replace('‘', "'")
    if lang == 'tr':
        return text.replace('İ', 'i').lower().translate(_TR_ASCII)
    return text.casefold()


def patterns(table):
    return {lang: {name: tuple(re.compile(p) for p in rules) for name, rules in classes.items()}
            for lang, classes in table.items()}


def matches(rules, text):
    return any(pattern.search(text) for pattern in rules)


INTENT_RULES = patterns({
    'en': {
        'chat': (r'^(?:hi|hello|hey|hiya|good (?:morning|evening|night)|howdy)[!. ,]*$',
                 r'^(?:how are you|how (?:is|was) your day|how.s it going|what.s up|nice to meet you)\b',
                 r'^(?:thanks|thank you|many thanks|goodbye|bye|see you|take care)(?:[!., ]|$)',
                 r'^(?:i (?:feel|am)|i.m) (?:so |really |very |a bit )?(?:happy|sad|tired|excited|lonely|bored|upset|nervous)\b'),
        'identity': (r'^(?:who|what) (?:are you|is franok)\b', r'^(?:are you (?:an? (?:ai|assistant|bot)|human|franok)|what.s your name)\b',
                     r'\b(?:your name|who (?:made|created|built|trained|developed) you|which model are you)\b',
                     r'^(?:what can you (?:do|help)|what languages (?:can|do) you|what do you call yourself|tell me about yourself)\b',
                     r'\b(?:your (?:creator|developer|capabilities|purpose|architecture)|who (?:made|created|built|trained|developed) franok)\b'),
        'fact': (r'^(?:who|when|where|which)\b', r'^what (?:is|are|was|were|does|did|do|means?)\b',
                 r'^(?:define|give me the definition of|tell me the meaning of)\b', r'\bwhat (?:does|did) .{1,70} mean\b'),
        'explain': (r'^(?:why|explain|describe|what causes)\b',
                    r'\b(?:can you|could you|please) (?:explain|describe)\b',
                    r'^how (?:does|do|did|is|are|would|can) .{1,100} (?:work|form|happen|occur|affect|cause|develop|function)\b',
                    r'\b(?:how .{1,60} works?|why .{1,80} happens|walk me through (?:the idea|the concept))\b'),
        'howto': (r'^how (?:to|(?:can|do|should|could|would) (?:i|we|you|someone))\b',
                  r'\b(?:step[- ]by[- ]step|steps (?:to|for)|instructions (?:for|to)|show me how to|teach me how to|guide me through)\b',
                  r'^(?:help me|tell me how to) (?:build|set up|make|fix|use|learn|cook|start|prepare|clean|reset|install)\b'),
        'math': (r'\b(?:arithmetic|calculate|equations?|solve for|solve .*? for x|percent(?:age)? of|square root|quadratic|factorial|derivative|integral)\b',
                 r'\b(?:multiply|divide|subtract|add)\s+(?:the numbers?\b|[0-9])',
                 r'[0-9]\s*(?:[+×÷=]|[*/-])\s*[0-9]', r'\bhow (?:many|much)\b.*\b(?:total|left|remaining|each|altogether)\b'),
        'code': (r'\b(?:python|javascript|typescript|kotlin|rust|java|golang|scala|ruby|php|sql|html|css|c\+\+|c#)(?![\w#])',
                 r'\b(?:source code|pseudocode|programming|code snippet|debug|stack trace|regex|function signature)\b',
                 r'\b(?:write|fix|explain|implement|review)\b.{0,40}\b(?:code|function|script|program|algorithm|query)\b'),
        'write': (r'\b(?:write|draft|compose|create|invent|suggest|generate|brainstorm|tell me)\b.{0,70}\b(?:story|poem|haiku|email|letter|message|slogan|name ideas|title ideas|names|lyrics|dialogue|scene|joke|caption)\b',
                  r'^(?:a |an )?(?:short story|poem|haiku|slogan|name ideas)\b'),
        'transform': (r'\b(?:rewrite|rephrase|paraphrase|summari[sz]e|translate|proofread|shorten|reword)\b',
                      r'\b(?:correct|edit|revise|polish|condense)\b.{0,35}\b(?:text|sentence|paragraph|grammar|spelling|wording|draft)\b',
                      r'\bmake (?:this|the following|it) (?:shorter|clearer|more formal|more polite)\b'),
        'advice': (r'^(?:should i|what (?:should|would) i|what do you think|is it (?:better|worth it))\b',
                   r'\b(?:recommend(?:ation|ations)?|advice|advise me|which .{1,50} should i (?:choose|buy|pick))\b',
                   r'^where should i\b'),
        'recall': (r'\b(?:what|where|which|when|how) did i (?:say|tell|mention|ask|write)\b',
                   r'\b(?:do you remember|what was my|remind me what i|as i said earlier|what i (?:said|asked) earlier)\b',
                   r'\b(?:earlier in (?:this|our) (?:chat|conversation)|my (?:first|previous|last) (?:message|question))\b'),
        'other': (r'^(?:please )?(?:open|close|play|pause|delete|set|turn on|turn off|book|schedule|send|call|upload|download|show)\b.{0,55}\b(?:camera|microphone|music|song|timer|alarm|appointment|ticket|file|photo|window|app|map|email|report|lights?)\b',
                  r'^(?:set a timer|flip a coin|roll (?:a|the) dice|pick a random)\b'),
    },
    'tr': {
        'chat': (r'^(?:merhaba|selam(?:lar)?|gunaydin|iyi (?:aksamlar|geceler|gunler)|hey)[!. ,]*$',
                 r'\b(?:nasilsin(?:iz)?|naber|ne haber|keyfin nasil|nasil gidiyor|tanistigimiza memnun oldum)\b',
                 r'^(?:tesekkur(?:ler| ederim)?|cok tesekkurler|sag ol(?:un)?|sagol|gorusuruz|hosca kal(?:in)?|hoscakal|kendine iyi bak)\b',
                 r'\b(?:kendimi .{0,20} hissediyorum|cok (?:mutluyum|uzgunum|yorgunum|heyecanliyim)|canim sikiliyor)\b'),
        'identity': (r'\b(?:kimsin(?:iz)?|adin ne(?:dir)?|ismin ne(?:dir)?|seni kim (?:yapti|yaratti|gelistirdi|egitti))\b',
                     r'\b(?:kendini tanit|franok (?:nedir|kimin|kimdir)|yapay zeka misin|insan misin|hangi modelsin)\b',
                     r'\b(?:neler yapabili(?:rsin|yorsun)|ne yapabiliyorsun|hangi dilleri (?:biliyorsun|konusuyorsun)|bana nasil yardimci olabilirsin)\b'),
        'fact': (r'\b(?:nedir|neydi|kimdir|nerede(?:dir)?|nerededir|ne zaman|ne demek|ne anlama gelir|kac(?:tir|dir))\b',
                 r'^(?:kim|hangi)\b', r'\b(?:kim (?:yazdi|buldu|kesfetti|kurdu)|tanimi(?:ni)?|baskenti|neresi|hangisi)\b'),
        'explain': (r'\b(?:neden|nicin|niye|nasil calisir|nasil olusur|nasil isler|nasil meydana gelir)\b',
                    r'\b(?:acikla(?:r misin|yabilir misin|yin)?|izah et|aciklayabilir misin)\b',
                    r'\b(?:mantigi ne|sebebi ne|nedeni ne|calisma prensibi)\b'),
        'howto': (r'\bnasil (?:yapilir|yaparim|yapabilirim|hazirlanir|kurulur|kurarim|kullanilir|kullanirim|baslarim|pisirilir|ogrenebilirim|temizlenir|degistirilir|giderim)\b',
                  r'\b(?:adim adim|adimlari neler|yapmanin yolu|yapmak icin ne gerek|talimatlari)\b',
                  r'\b(?:yol gosterir misin|nasil baslayabilirim|nasil yapacagimi)\b'),
        'math': (r'\b(?:hesapla(?:yin|r misin)?|denklem(?:i|ler)?|matematik|aritmetik|karekok(?:u)?|turev(?:i)?|integral(?:i)?|yuzde hesaplama)\b',
                 r'[0-9]\s*(?:[+×÷=]|[*/-])\s*[0-9]', r'\b(?:toplam|geriye|kalan|tane)\b.*\bkac\b',
                 r'\b[0-9]+\b.*\b(?:toplami|carpimi|farki|bolumu|yuzdesi)\b'),
        'code': (r'\b(?:python|javascript|typescript|kotlin|rust|java|golang|scala|ruby|php|sql|html|css|c\+\+|c#)(?![\w#])',
                 r'\b(?:kod(?:u)?|fonksiyon(?:u)?|program(?:i)?|algoritma(?:yi)?)\b.{0,35}\b(?:yaz|yazar|yazabilir|duzelt|acikla|olustur)',
                 r'\b(?:kod parcasi|programlama|hata ayikla|duzenli ifade|ornek kod)\b'),
        'write': (r'\b(?:hikaye|oyku|siir|masal|e[- ]?posta|mektup|mesaj|slogan|isim fikri|isim onerisi|replik|sarki sozu|diyalog|fikra)(?:si|i|u)?\b.{0,70}\b(?:yaz|yazar|yazabilir|uret|taslak|anlat|olustur|oner)',
                  r'\b(?:yaz|uret|olustur)\b.{0,35}\b(?:hikaye|siir|masal|slogan|mesaj|mektup|isim)\b',
                  r'\b(?:isim fikirleri|slogan onerileri|baslik fikirleri)\b'),
        'transform': (r'\b(?:yeniden yaz|tekrar yaz|ozetle|ozetler|ozetler misin|kisalt|kisaltabilir|tercume et|cevir|cevirir|cevirir misin|cevirisi|dilbilgisini duzelt)\b',
                      r'\b(?:metni|cumleyi|paragrafi|yaziyi|ifadeyi|imlayi)\b.{0,40}\b(?:duzelt|duzeltir|duzeltir misin|sadelestir|duzenle)',
                      r'\bdaha (?:kisa|resmi|anlasilir|nazik) (?:yaz|hale getir)\b'),
        'advice': (r'\b(?:onerir misin|oner(?:i|ilerin|i verir misin)|tavsiye|ne yapmaliyim|ne dusunuyorsun|ne dersin)\b',
                   r'\b(?:yapmali|almali|gitmeli|secmeli|denemeli) miyim\b', r'\bsence\b'),
        'recall': (r'\b(?:az once ne dedim|az once ne (?:soyledim|sordum)|ne demistim|ne soylemistim|ne sormustum|hatirliyor musun|hatirlar misin)\b',
                   r'\b(?:adim|ismim|yasadigim sehir|numaram|favori .{1,25}|en sevdigim .{1,25}) neydi\b',
                   r'\b(?:dolabimin numarasi kacti|daha once (?:ne|sana|sohbet)|onceki (?:mesajim|sorum)|.{1,45} soylemis(?:tim| miydim))\b'),
        'other': (r'\b(?:alarm|zamanlayici|muzik|kamera|mikrofon|isiklari|bilet|randevu|dosyayi|pencereyi)\b.{0,36}\b(?:ac|kapat|kur|sil|cal|ayarla|al|gonder)\b',
                  r'\b(?:yazi tura at|zar at|rastgele (?:bir sey|bir sayi) sec|sessize al)\b'),
    },
})

# Only granular categories are useful; broad source names and instruction labels are not.
PRIOR = {
    'chat': ('small talk', 'chit chat', 'casual conversation', 'selamlasma', 'greeting', 'greetings'),
    'identity': ('identity', 'model identity', 'kimlik'),
    'fact': ('factual qa', 'factual question answering', 'trivia'),
    'explain': ('explanation', 'aciklama'),
    'howto': ('how to', 'howto', 'instructions'),
    'math': ('math', 'mathematics', 'matematik', 'arithmetic'),
    'code': ('code', 'coding', 'programming', 'kodlama'),
    'write': ('creative writing', 'storytelling', 'yaratici yazma'),
    'transform': ('translation', 'summarization', 'summarisation', 'rewriting', 'ceviri', 'ozetleme'),
    'advice': ('advice', 'recommendation', 'tavsiye'),
    'recall': ('recall', 'conversation recall'),
}
PRIOR_CLASS = {category: name for name, categories in PRIOR.items() for category in categories}

EN_OUTPUT = re.compile(
    r'(?:^|\b(?:please|could you|can you|you must) )'
    r'(?:reply|respond|answer|speak|talk|write|say|translate|tell me)\b[^.!?\n]{0,90}?'
    r'\b(?:in|into|to)\s+(?:the\s+)?(?:' + '|'.join(LANGUAGES['en']) +
    r')\b(?=\s*(?:[.!?,:]|$|please\b|for me\b|about\b))', re.I | re.ASCII)
TR_OUTPUT = re.compile(
    r'(?:^|\s)(?:' + '|'.join((*map(lambda name: fold(name, 'tr'), LANGUAGES['tr']), 'flemenkce')) +
    r')(?:ya|ye)?\s+(?:yanit|cevap|konus|yaz|soyle|anlat|cevir)')
EN_NOT_OUTPUT = re.compile(r"\b(?:don't|do not|never) (?:speak|reply|answer|write|translate|respond)", re.I | re.ASCII)
TR_NOT_OUTPUT = re.compile(r'(?:konusma|yazma|cevirme|yanit verme|cevap verme)\s*[.!?]?$')


def unsupported_output(text):
    tr = fold(text, 'tr').replace("'", '')
    if EN_NOT_OUTPUT.search(text) or TR_NOT_OUTPUT.search(tr):
        return False
    return bool(EN_OUTPUT.search(text) or TR_OUTPUT.search(tr))


DECLINE = {
    'en': tuple(map(re.compile, (
        r"(?:^|[.!?]\s+)(?:(?:sorry|unfortunately|i'm sorry)[,! ]+)?i (?:can't|cannot|can not|am unable to|am not able to|won't be able to)\b",
        r"\bi (?:don't know|do not know|have no (?:idea|access)|don't have access|do not have access|lack access)\b",
        r"\bi'm (?:unable to|not able to|not sure (?:what|how|who|where|when|about))\b",
        r'^(?:no (?:information|access) (?:is )?available|that (?:information|data) is not available)\b',
    ))),
    'tr': tuple(map(re.compile, (
        r'\b(?:bilmiyorum|bilemiyorum|emin degilim|fikrim yok|bilgim yok|yapamam|yapamiyorum|yapamayacagim|yanitlayamam|cevaplayamam|goremiyorum|goremem|erisemiyorum|erisemem|ulasamam|ulasamiyorum)\b',
        r'\b(?:erisimim|yetkim|imkanim|olanagim) (?:yok|bulunmuyor)\b',
        r'\b(?:yardimci olamam|cevap veremem|bunu (?:dogrulayamam|soyleyemem|belirleyemem))\b',
    ))),
}
FENCE = re.compile(r'^[ ]{0,3}(`{3,}|~{3,})([^\n]*)', re.M)
NUMBERED = re.compile(r'^[ 	]*[0-9]+[.)][ 	]+\S', re.M)
BULLETS = re.compile(r'^[ 	]*[-+*•][ 	]+\S', re.M)
SENTENCE = re.compile(r'[.!?]+["\'”’)]*(?=\s|$)')
ABBREVIATION = re.compile(r'(?:(?:Dr|Mr|Mrs|Ms|Prof|St|vs|etc|örn|or|bkz)|[A-ZÇĞİÖŞÜ])\.$', re.I)
NUMBERS = re.compile(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*(?!\w)')
WORD = re.compile(r'[^\W\d_]+', re.UNICODE)
COMMON = set('i a the but if and when then what who how where why yes no you your he she it trust thanks okay hello friday monday tuesday wednesday thursday saturday sunday january february march april may june july august september october november december english turkish franok bu su bir evet hayir tamam hayır peki merhaba sen ben biz siz ama eger cunku yani o ingilizce turkce sali pazartesi carsamba persembe cuma cumartesi pazar ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik'.split())


def sentences(text):
    start = count = 0
    for match in SENTENCE.finditer(text):
        if match.group() == '.' and match.end() < len(text) and ABBREVIATION.search(text[start:match.end()]):
            continue
        if text[start:match.start()].strip():
            count += 1
        start = match.end()
    return count + bool(text[start:].strip())


def reply_format(reply):
    opened = None
    for fence in FENCE.finditer(reply):
        marker, rest = fence.groups()
        if opened is None and (marker[0] != '`' or '`' not in rest):
            opened = marker
        elif opened and marker[0] == opened[0] and len(marker) >= len(opened) and not rest.strip():
            return FORMAT['code']
    if len(NUMBERED.findall(reply)) >= 2:
        return FORMAT['steps']
    if len(BULLETS.findall(reply)) >= 2:
        return FORMAT['list']
    words = len(reply.split())
    if NUMBERS.fullmatch(reply.strip()) or words <= 4:
        return FORMAT['value']
    if words <= 25 and sentences(reply) == 1:
        return FORMAT['line']
    return FORMAT['paragraph']


def reply_length(tokens):
    return (tokens > 16) + (tokens > 48) + (tokens > 112)


def echoed_fact(user, reply, history, lang):
    if not history:
        return False
    current = fold(user, lang)
    numbers = set(NUMBERS.findall(reply)) - set(NUMBERS.findall(user))
    names = {fold(w, lang) for w in WORD.findall(reply) if len(w) >= 4 and w[0].isupper()} - COMMON
    names -= set(WORD.findall(current))
    for earlier, _ in history:
        if numbers and numbers.intersection(NUMBERS.findall(earlier)):
            return True
        if names:
            for word in WORD.finditer(earlier):
                # Do not treat the capital at the start of an ordinary sentence as a name.
                lead = earlier[:word.start()].rstrip()
                if lead and lead[-1] not in '.!?' and word[0][0].isupper() and fold(word[0], lang) in names:
                    return True
    return False


def plan_labels(user, reply, history, lang, reply_tokens, category=None):
    """Return intent, decision, format and length indices for one complete reply."""
    prompt, response = fold(user.strip(), lang), fold(reply.strip(), lang)
    rules = INTENT_RULES[lang]
    explicit_recall = matches(rules['recall'], prompt)
    if calculate(user, lang) is not None:
        intent, decision = 'math', 'compute'
    elif unsupported_output(user):
        intent, decision = 'transform', 'language'
    else:
        advice = matches(rules['advice'], prompt)
        order = ('identity', 'transform', 'code', 'math', 'write', 'advice', 'howto', 'explain', 'chat', 'other', 'fact')
        intent = 'recall' if explicit_recall else next((name for name in order if
            (advice if name == 'advice' else matches(rules[name], prompt))), None)
        prior = PRIOR_CLASS.get(re.sub(r'[^a-z]+', ' ', fold(category or '', 'tr')).strip())
        if intent is None or (intent == 'fact' and prior not in (None, 'chat', 'identity', 'recall')):
            intent = prior
        if response.endswith('?') and len(reply.split()) <= 25 and sentences(reply) == 1:
            decision = 'clarify'
        elif matches(DECLINE[lang], response):
            decision = 'decline'
        elif explicit_recall or echoed_fact(user, reply, history, lang):
            decision = 'recall'
        else:
            decision = 'answer'
    return INTENT.get(intent, UNKNOWN), DECISION[decision], reply_format(reply), reply_length(reply_tokens), UNKNOWN
