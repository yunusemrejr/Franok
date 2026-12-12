// Fixtures are generated locally, with no transcript or model service access.
import { keys } from '../web/evidence-features.mjs';
import { observe } from '../web/copy-features.mjs';

const forms = [
  {
    fields: ['door sign','event title','student id','desk','room name','workplace','flight time','office number'],
    values: ['Pear Lane','Opal','tulip','22','X-405','5:30','oak tree','Ivy Grove Park'],
    positive: [
      'My # is $', 'My # says $', 'Our # shows $', 'Our # was $', 'The # is now $', '#: $', 'Remember my # = $',
      'Actually, change my # to $', 'Change the # to $', 'Please set # to $', 'I changed our # to $',
      'My # is called $', 'I chose $ for my #', 'We picked $ for the #', 'Use $ as my #',
      'I assigned $ to the #', 'The # was at $', 'Our # is in $', 'Please remember that my # is $',
      'My # is $ now', 'I updated my # to $', 'My # is named $', 'Make $ the #', 'Our # is $!',
    ],
    negative: ['What is my #?', 'My # might be $', 'The # is unknown', 'Her # is $', 'Cancel the #',
      'I forgot my #', 'Our # is not $', 'Can you suggest a #?', 'Your # is $', 'Tell me my #', 'I like my #',
      'Our # is', 'The #', 'Please change my #', 'Find the # for me', 'My previous # was $'],
  }, {
    fields: ['bina adı','okul numaram','şehir','takım kodu','semt','oda numarası','adresim','çanta rengi'],
    values: ['Ihlamur','İnci','sarı','Kuzey Kapısı','E-23','807','gümüş gri','Anadolu Kültür Merkezi'],
    positive: ['Benim # $', '#: $', '# = $', '# artık $', 'Yeni # $', '# olarak $ seçtim', '# için $ seçtim',
      '# için $ kullan', 'Lütfen # olarak $ kullan', '# $ olsun', 'Benim # artık $', 'Hatırla, # $',
      '# için yeni değer $', '# $ olarak değiştir', '# $', '# $ olarak belirledim'],
    negative: ['# neydi?', '# ne?', 'Benim # $ değil', 'Onun # $', 'Senin # $', '# bilmiyorum',
      '# unut', 'Belki # $', '# iptal', '# seç', 'Bana # söyle', '# için', 'Benim #', '# artık'],
  },
];
for (const {fields,values,positive,negative} of forms) {
  for (const field of fields) for (const value of values) for (const form of [...positive,...negative]) {
    const sentence = form.replace('#',field).replace('$',value);
    const {input,tokens} = observe(keys(field),sentence);
    const start = positive.includes(form) ? sentence.indexOf(value) : -1;
    const target = tokens.map(t => start < 0 || t.index < start || t.index >= start + value.length ? 0 : t.index === start ? 1 : 2);
    if (start !== -1 && !target.includes(1)) throw Error(sentence);
    console.log(JSON.stringify({input,target}));
  }
}
