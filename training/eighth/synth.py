"""Seeded bilingual, template-correct training examples."""
import random

from training.sixth.tokenizer import BOS, END, USER, ASSISTANT, EN, TR, SYSTEM


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def chat(tok, lang, turns, limit=None):
    """Return token IDs, assistant-only mask and answer weights, preserving complete turns."""
    if lang not in ('en', 'tr'):
        raise ValueError('language must be en or tr')
    system = "You are Franok. Answer in English." if lang == 'en' else "Sen Franok'sun. Türkçe yanıt ver."
    ids = [BOS, EN if lang == 'en' else TR, SYSTEM, *encode(tok, system), END]
    mask, weights = [False] * len(ids), [1.] * len(ids)
    for user, answer in turns:
        u, a = encode(tok, user), encode(tok, answer)
        segment = [USER, *u, END, ASSISTANT, *a, END]
        ids.extend(segment)
        mask.extend([False] * (len(u) + 3) + [True] * (len(a) + 1))
        weights.extend([1.] * (len(u) + 3) + [3.] * len(a) + [1.])
    if limit is not None and len(ids) > limit:
        raise ValueError(f'conversation requires {len(ids)} tokens, exceeds {limit}')
    return ids, mask, weights


POOLS = {
    'train': {
        'names': ('Mira', 'Deniz', 'Arda', 'Selin'), 'cities': ('Ankara', 'Bursa', 'London', 'Paris'),
        'codes': ('4172', '5831', '6924', '7358'), 'colors': ('blue', 'green', 'mavi', 'yeşil'),
        'objects': ('pencils', 'books', 'kalem', 'kitap'), 'topics': ('gardening', 'music', 'bahçe', 'müzik'),
        'projects': ('Atlas', 'Pera', 'Orion', 'Lale'),
    },
    'val': {
        'names': ('Elif', 'Cem', 'Nora', 'Felix'), 'cities': ('Adana', 'Konya', 'Rome', 'Oslo'),
        'codes': ('8246', '9137', '2765', '3549'), 'colors': ('red', 'yellow', 'kırmızı', 'sarı'),
        'objects': ('coins', 'maps', 'bozuk para', 'harita'), 'topics': ('astronomy', 'theatre', 'gökbilim', 'tiyatro'),
        'projects': ('Vega', 'Defne', 'Sirius', 'Yıldız'),
    },
}


def _pool(split):
    if split not in POOLS:
        raise ValueError('split must be train or val')
    return POOLS[split]


def recall(tok, seed, lang='en', length=512, split='train'):
    rng = random.Random(seed)
    pool = _pool(split)
    if length < 32:
        raise ValueError('recall length must be at least 32')
    name, city, code, project = (rng.choice(pool[k]) for k in ('names', 'cities', 'codes', 'projects'))
    color = rng.choice(pool['colors'][:2] if lang == 'en' else pool['colors'][2:])
    values = [name, code, city, project, color]
    if lang == 'en':
        facts = [f'The lead is {name}.', f'The code is {code}.', f'The meeting is in {city}.', f'The project is {project}.', f'The colour is {color}.']
        qs = [('Who leads?', 'Name the lead.'), ('What is the code?', 'Recall the code.'), ('Where is the meeting?', 'Name the meeting city.'), ('Which project?', 'Name the project.'), ('What colour?', 'Recall the colour.')]
        filler = ('The schedule is still being reviewed.', 'Other ideas were discussed.', 'The team checked its notes.')
        ack, join = 'Understood.', ' Also, '
    else:
        facts = [f'Sorumlu {name}.', f'Kod {code}.', f'Toplantı {city} kentinde.', f'Proje {project}.', f'Renk {color}.']
        qs = [('Sorumlu kim?', 'Sorumlunun adı ne?'), ('Kod neydi?', 'Kodu hatırlat.'), ('Toplantı nerede?', 'Toplantı kentini söyle.'), ('Hangi proje?', 'Projenin adı ne?'), ('Renk neydi?', 'Rengi hatırlat.')]
        filler = ('Takvim henüz inceleniyor.', 'Başka fikirler de konuşuldu.', 'Ekip notlarını gözden geçirdi.')
        ack, join = 'Anladım.', ' Ayrıca, '
    chosen = rng.sample(range(5), rng.randint(2, 5))
    targets = rng.sample(chosen, 2 if rng.randrange(3) == 0 else 1)
    question = join.join(rng.choice(qs[i]) for i in targets)
    answer = ', '.join(values[i] for i in targets)
    # Distinct framing keeps the prompt spaces disjoint, including identical seeds.
    marker = ('Training note: ' if split == 'train' else 'Archive note: ') if lang == 'en' else ('Çalışma notu: ' if split == 'train' else 'Arşiv notu: ')
    turns = [(marker + facts[i], ack) for i in chosen]
    turns.insert(rng.randrange(len(turns) + 1), (marker + rng.choice(filler), ack))
    turns.append((marker + question, answer))
    ids, mask, weights = chat(tok, lang, turns)
    if len(ids) > length:
        raise ValueError('length too short to hold the facts and reply')
    filler_ids = encode(tok, ' '.join(rng.sample(filler, len(filler))) + ' ')
    extra = length - len(ids)
    if extra and filler_ids:
        starts = [i for i, token in enumerate(ids) if token == USER]
        # Spread the remaining context across all user turns, including before and after facts.
        for pos_index, pos in reversed(list(enumerate(starts))):
            count = extra // len(starts) + (pos_index < extra % len(starts))
            fill = (filler_ids * ((count + len(filler_ids) - 1) // len(filler_ids)))[:count]
            ids[pos+1:pos+1] = fill; mask[pos+1:pos+1] = [False] * count; weights[pos+1:pos+1] = [1.] * count
    return ids, mask, weights


def reading(tok, seed, lang='en', split='train'):
    rng = random.Random(seed); pool = _pool(split)
    name, city = rng.choice(pool['names']), rng.choice(pool['cities'])
    options = list(pool['cities']); rng.shuffle(options)
    if lang == 'en':
        place = 'library' if split == 'train' else 'museum'
        passage = f'{name} works in a {place} in {city}. It opens on weekdays.'
        questions = [(f'Which city does {name} work in?', city), (f'Which city is the {place} in? ' + ' '.join(f'{chr(65+i)}) {x}' for i,x in enumerate(options)), f'{chr(65+options.index(city))}) {city}'), (f'What is the {place} phone number?', 'Not mentioned in the passage.')]
    else:
        place = 'kütüphanede' if split == 'train' else 'müzede'
        place_nom = 'Kütüphane' if split == 'train' else 'Müze'
        passage = f'{name}, {city} kentindeki {place} çalışıyor. {place_nom} hafta içi açık.'
        questions = [(f'{name} hangi kentte çalışıyor?', city), (f'{place_nom} hangi kentte? ' + ' '.join(f'{chr(65+i)}) {x}' for i,x in enumerate(options)), f'{chr(65+options.index(city))}) {city}'), (f'{place_nom} telefon numarası nedir?', 'Metinde belirtilmiyor.')]
    q, a = questions[seed % 3]
    return chat(tok, lang, [(passage + ' ' + q, a)])


def reasoning(tok, seed, lang='en', kind=None, split='train'):
    rng = random.Random(seed); pool = _pool(split)
    a, b, c = rng.randrange(5, 30), rng.randrange(2, 15), rng.randrange(1, 5)
    kind = kind or ('math', 'logic', 'clarify', 'decline', 'code')[seed % 5]
    obj = rng.choice(pool['objects'][:2] if lang == 'en' else pool['objects'][2:])
    if lang == 'en':
        clarify_pool = (
            [('Open the file.', 'Which file should I open?'), ('Send the report.', 'Which report should I send?'), ('Change the date.', 'Which date should I change?')]
            if split == 'train' else
            [('Archive the folder.', 'Which folder should I archive?'), ('Update the schedule.', 'Which schedule should I update?'), ('Compare the two drafts.', 'Which two drafts should I compare?')]
        )
        decline_pool = (
            [('What is in my private notebook?', 'I cannot access your notebook, so I do not know.'), ('What will tomorrow’s lottery numbers be?', 'I cannot know the future lottery numbers.'), ('What is my current location?', 'I cannot determine your current location.')]
            if split == 'train' else
            [('Read the password on my sticky note.', 'I cannot see your physical notes, so I cannot read it.'), ('Who will win next year’s match?', 'I cannot know the outcome of a future match.'), ('Check the balance in my bank account.', 'I do not have access to your bank account.')]
        )
        code_pair = (
            ('Write a Python function that adds two numbers.', 'def add(a, b):\n    return a + b')
            if split == 'train' else
            ('Write a Python function that multiplies two numbers.', 'def multiply(a, b):\n    return a * b')
        )
        pairs = {'math': (f'A box has {a} {obj}. It receives {b} more, then gives away {c}. How many remain?', f'{a} + {b} - {c} = {a+b-c}.'),
                 'logic': (f'{pool["names"][0]} arrives before {pool["names"][1]}, and {pool["names"][1]} arrives before {pool["names"][2]}. Who arrives last?', pool['names'][2]),
                 'clarify': rng.choice(clarify_pool),
                 'decline': rng.choice(decline_pool),
                 'code': code_pair}
    else:
        clarify_pool = (
            [('Dosyayı aç.', 'Hangi dosyayı açmamı istiyorsun?'), ('Raporu gönder.', 'Hangi raporu göndermemi istiyorsun?'), ('Tarihi değiştir.', 'Hangi tarihi değiştirmemi istiyorsun?')]
            if split == 'train' else
            [('Klasörü arşivle.', 'Hangi klasörü arşivlememi istiyorsun?'), ('Programı güncelle.', 'Hangi programı güncellememi istiyorsun?'), ('İki taslağı karşılaştır.', 'Hangi iki taslağı karşılaştırmamı istiyorsun?')]
        )
        decline_pool = (
            [('Özel defterimde ne yazıyor?', 'Defterine erişemediğim için bilmiyorum.'), ('Yarınki piyango numaraları ne olacak?', 'Gelecekteki piyango numaralarını bilemem.'), ('Şu an neredeyim?', 'Şu anki konumunu belirleyemem.')]
            if split == 'train' else
            [('Masamdaki notta hangi şifre var?', 'Fiziksel notlarını göremediğim için bilemem.'), ('Gelecek yılki maçı kim kazanacak?', 'Gelecekteki bir maçın sonucunu bilemem.'), ('Banka hesabımdaki bakiyeyi kontrol et.', 'Banka hesabına erişimim olmadığı için kontrol edemem.')]
        )
        code_pair = (
            ('İki sayıyı toplayan bir Python fonksiyonu yaz.', 'def topla(a, b):\n    return a + b')
            if split == 'train' else
            ('İki sayıyı çarpan bir Python fonksiyonu yaz.', 'def carp(a, b):\n    return a * b')
        )
        pairs = {'math': (f'Bir kutuda {a} {obj} var. {b} tane daha geliyor, ardından {c} tanesi veriliyor. Kaç tane kalır?', f'{a} + {b} - {c} = {a+b-c}.'),
                 'logic': (f'{pool["names"][0]}, {pool["names"][1]} kişisinden önce; {pool["names"][1]} ise {pool["names"][2]} kişisinden önce geliyor. En son kim geliyor?', pool['names'][2]),
                 'clarify': rng.choice(clarify_pool),
                 'decline': rng.choice(decline_pool),
                 'code': code_pair}
    prompt, answer = pairs[kind]
    return chat(tok, lang, [(prompt, answer)])
