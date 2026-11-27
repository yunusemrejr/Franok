import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {Tokenizer} from '../web/tokenizer.mjs';

const tokenizerPath = process.argv[2] || 'web/tokenizer.json';
const english = [
  'The morning light fell across the kitchen table.',
  'She asked whether the train had already left the station.',
  'A quiet library is the best place to read a long book.',
  'The engineers reviewed the design before the meeting started.',
  'He said the coffee was too hot to drink right away.',
  'Snow covered the road, and the buses ran late all morning.',
  'Our neighbor keeps a small garden behind the garage.',
  'The report lists three reasons for the delay.',
  'I would rather walk than wait for the next bus.',
  'The children built a sand castle near the water.',
  'Please close the window before you leave the room.',
  'The old bridge was repaired last summer.',
  'We need a clearer description of the problem.',
  'The cat slept on the warm keyboard for an hour.',
  'A good test fails before the fix and passes after it.',
  'Numbers like 3.14 and 12345 appear in the notes.',
  'The value 3.14159 is close to pi.',
  'Visit https://example.com/docs for the full guide.',
  'Send the file to team@example.com by Friday.',
  'The meeting starts at 09:30 and ends at 11:00.',
  'He wrote "yes" in the margin and moved on.',
  "It's not clear why the build failed again.",
  'Wait! The door is still open.',
  'The list includes apples, pears, and plums.',
  'She measured 12.5 cm and wrote it down.',
  'A URL such as http://localhost:8080/health returns OK.',
];
const turkish = [
  'Sabah ışığı mutfak masasına düştü.',
  'Trenin istasyondan ayrılıp ayrılmadığını sordu.',
  'Sessiz bir kütüphane uzun bir kitap okumak için en iyi yerdir.',
  'Mühendisler toplantı başlamadan önce tasarımı gözden geçirdi.',
  'Kahvenin hemen içilemeyecek kadar sıcak olduğunu söyledi.',
  'Kar yolu kapladı ve otobüsler sabah boyunca gecikti.',
  'Komşumuz garajın arkasında küçük bir bahçe tutuyor.',
  'Rapor gecikmenin üç nedenini listeliyor.',
  'Bir sonraki otobüsü beklemektense yürümeyi tercih ederim.',
  'Çocuklar suyun kenarında kumdan bir kale yaptı.',
  'Lütfen odadan çıkmadan önce pencereyi kapat.',
  'Eski köprü geçen yaz onarıldı.',
  'Sorunun daha açık bir tanımına ihtiyacımız var.',
  'Kedi bir saat boyunca sıcak klavyede uyudu.',
  'İyi bir test düzeltmeden önce başarısız olur, sonra geçer.',
  "İstanbul'da ılık bir akşam geçirdik.",
  'Güneşli bir günde çocuklar bahçede oynuyor.',
  'Öğrenciler sınav sonuçlarını merakla bekliyor.',
  'Şişedeki su çok soğuktu, bu yüzden çay istedim.',
  'Üçüncü katın asansörü yine bozuldu.',
  'Küçük çocuk güvercinlere ekmek verdi.',
  'Yarın sabah dokuzda buluşalım.',
  'Bu cümlede İ, ı, ş, ğ, ü, ö ve ç harfleri var.',
  'Fiyat 1.250,50 TL olarak açıklandı.',
  'Göğüs ağrısı şikayetiyle hastaneye gitti.',
  'Işık hızı saniyede yaklaşık 300.000 kilometredir.',
];
const code = [
  'const total = items.reduce((sum, x) => sum + x.price, 0);',
  'function add(a, b) {\n\treturn a + b;\n}',
  'if (x === null) {\n  throw new Error("missing value");\n}',
  'for (let i = 0; i < 10; i++) {\n\tconsole.log(i);\n}',
  'def greet(name):\n    return f"Hello, {name}!"',
  'class Parser:\n\tdef __init__(self, text):\n\t\tself.text = text',
  'SELECT id, name FROM users WHERE active = 1 ORDER BY name;',
  '{"name": "franok", "version": "0.6.0", "ok": true}',
  'curl -sS https://api.example.com/v1/models | jq .',
  'const config = { model: "franok", layers: 12, width: 768 };',
  'try {\n\tawait save(file);\n} catch (err) {\n\tconsole.error(err);\n}',
  'items.forEach((item) => {\n  console.log(item.id, item.name);\n});',
  'let buffer = new Uint8Array(1024);',
  'assert.equal(tok.decode(ids), line);',
  'https://huggingface.co/franok/model/resolve/main/tokenizer.json',
  'for i in range(10):\n\tprint(i * 3.14)',
  'export function load(path) {\n\treturn JSON.parse(fs.readFileSync(path));\n}',
  'git commit -m "Fix tokenizer parity"',
  'const re = / ?[\\p{L}\\p{M}]+| ?\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+/gu;',
  '\t\tindented with two tabs',
  '    indented with four spaces',
  'x = 12345; y = 3.14; z = x / y;',
  'npm run test -- --tokenizer web/tokenizer.json',
  'SELECT * FROM events WHERE created_at >= "2026-01-01";',
  '# comment line\n\n\tvalue = 42',
  'const sql = `SELECT ${cols} FROM ${table}`;',
];
const edge = [
  '',
  '   ',
  '\t',
  '\n',
  '  leading spaces',
  'trailing spaces   ',
  'left    middle      right',
  'tab\tseparated\tvalues',
  'mixed\t \n  spaces',
  '🐈',
  'İyi geceler 🌙✨',
  'emoji between words 🐈 and text',
  '3.14',
  '12345',
  '12345678901234567890',
  'a1b2c3',
  'é combining',
  'مرحبا بالعالم',
  '你好，世界。123',
  'Ω≈ç√∫˜µ≤≥÷',
  '   \t  ',
  'word',
  'a',
  ' \t\n ',
  'email: user.name+tag@example.co.uk',
  'path/to/file.txt',
  "don't",
  '---',
  '<user> hello <end>',
  ' non-breaking space ',
  'price: 1.250,50 TL',
  'https://example.com/path?x=1&y=2',
];
const lines = [];
for(const line of [...english, ...turkish, ...code, ...edge]) lines.push(line, line + '   ', ' ' + line, '\t' + line);
const corpus = fs.existsSync('tests/tokenizer_lines.json')
  ? JSON.parse(fs.readFileSync('tests/tokenizer_lines.json', 'utf8'))
  : lines;
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'franok-tokenizer-'));
const corpusPath = path.join(dir, 'lines.json');
fs.writeFileSync(corpusPath, JSON.stringify(corpus));
let reference;
try {
  reference = JSON.parse(execFileSync(
    '.venv/bin/python',
    ['tests/tokenizer_reference.py', tokenizerPath, corpusPath],
    {encoding: 'utf8', maxBuffer: 1 << 26},
  ));
} finally {
  fs.rmSync(dir, {recursive: true, force: true});
}
const tok = new Tokenizer(JSON.parse(fs.readFileSync(tokenizerPath, 'utf8')));
let roundTrips = 0;
for(let i = 0; i < corpus.length; i++) {
  const ids = tok.encode(corpus[i]);
  if(JSON.stringify(ids) !== JSON.stringify(reference[i])) {
    console.error(`Mismatch on line ${i}: ${JSON.stringify(corpus[i])}`);
    console.error('JS    ', JSON.stringify(ids));
    console.error('Python', JSON.stringify(reference[i]));
    process.exit(1);
  }
  if(reference[i].every(id => id >= 16)) {
    const text = tok.decode(ids);
    if(text !== corpus[i]) {
      console.error(`Decode mismatch on line ${i}: ${JSON.stringify(corpus[i])} -> ${JSON.stringify(text)}`);
      process.exit(1);
    }
    roundTrips++;
  }
}
console.log(`${corpus.length} lines match tokenizers; ${roundTrips} round-trip through decode.`);
