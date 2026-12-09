"""Seeded logic, mathematics and computer-science puzzles with independently verified answers.

python -m training.v2.logic --count 1300 --seed 5 --out work/v2/logic.jsonl --lang en,tr

--count is the number of output rows. One randomly selected phrasing is written for each puzzle.
Puzzles are spread evenly across the thirteen families and across the languages chosen with --lang.

Every answer comes from a solver kept apart from the code that invented the puzzle: brute-force enumeration for
the island, seating, syllogism and counting rows, SymPy differentiation, integration and limits for the calculus
and asymptotic rows, exact integer arithmetic checked against SymPy for number theory, recurrence iteration for
sequences, and a direct algorithm simulation for the sorting and breadth-first rows. A puzzle whose solver does
not confirm the answer is dropped instead of written.
"""

import argparse
import json
import random
import re
import sys
import unicodedata
from math import comb, factorial, perm
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product

import sympy


FAMILIES = (
    'knights_knaves', 'ordering', 'syllogism', 'proposition', 'equations', 'calculus',
    'number_theory', 'counting', 'sequence', 'base', 'big_o', 'trace', 'boolean',
)
LANGS = ('en', 'tr')
KIND = {'en': ('knight', 'knave'), 'tr': ('şövalye', 'haydut')}


def answer_line(lang, answer):
    return ('Answer: ' if lang == 'en' else 'Cevap: ') + answer


def compose(lang, steps, answer):
    if steps:
        body = '\n'.join(f'{i}. {step}' for i, step in enumerate(steps, 1))
        return f'{body}\n{answer_line(lang, answer)}'
    return answer_line(lang, answer)


def emit(source, lang, question, steps, answer, direct=False):
    if direct:
        sentence = f'The result is {answer}.' if lang == 'en' else f'Sonuç {answer}.'
        assistant = f'{sentence}\n{answer_line(lang, answer)}'
    else:
        assistant = compose(lang, steps, answer)
    return {
        'source': source,
        'lang': lang,
        'turns': [{'user': question, 'assistant': assistant}],
        'reasoning': 'direct' if direct else 'stepwise',
        'answer': answer,
    }


def split(total, parts):
    """Split total into parts counts that differ by at most one."""
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def number_text(value):
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else f'{value.numerator}/{value.denominator}'
    if isinstance(value, sympy.Rational) and value.q == 1:
        return str(value.p)
    return sympy.sstr(value)


def expr_text(expression):
    return sympy.sstr(expression).replace('**', '^').replace('log(', 'ln(')


def classify(lang, assignment):
    knight, knave = KIND[lang]
    return ', '.join(f'{person}: {knight if is_knight else knave}' for person, is_knight in assignment)


# --- Knights and knaves -------------------------------------------------------------------------------------

def _statement_holds(kind, assignment, speaker, target):
    knight = assignment[speaker]
    if kind == 'self_knave':
        return not knight
    if kind == 'is_knave':
        return not assignment[target]
    if kind == 'is_knight':
        return assignment[target]
    if kind == 'same':
        return knight == assignment[target]
    if kind == 'different':
        return knight != assignment[target]
    if kind == 'at_least_one_knave':
        return not knight or not assignment[target]
    raise ValueError(f'unknown statement {kind!r}')


def solve_knights_knaves(people, statements):
    """Every assignment of knight or knave that keeps each statement consistent with its speaker."""
    solutions = []
    for bits in product((False, True), repeat=len(people)):
        assignment = dict(zip(people, bits))
        if all(assignment[speaker] == _statement_holds(kind, assignment, speaker, target)
               for speaker, kind, target in statements):
            solutions.append(assignment)
    return solutions


def statements_text(lang, statements):
    says = 'says' if lang == 'en' else 'der'
    lines = []
    for speaker, kind, target in statements:
        if kind == 'self_knave':
            claim = 'I am a knave.' if lang == 'en' else 'Ben bir haydutum.'
        elif kind == 'is_knave':
            claim = f'{target} is a knave.' if lang == 'en' else f'{target} bir hayduttur.'
        elif kind == 'is_knight':
            claim = f'{target} is a knight.' if lang == 'en' else f'{target} bir şövalyedir.'
        elif kind == 'same':
            claim = f'{target} and I are the same type.' if lang == 'en' else f'{target} ve ben aynı türdeniz.'
        elif kind == 'different':
            claim = f'{target} and I are of different types.' if lang == 'en' else f'{target} ve ben farklı türlerdeniz.'
        else:
            claim = 'At least one of us is a knave.' if lang == 'en' else 'En az birimiz haydutuz.'
        lines.append(f'{speaker} {says}: "{claim}"')
    return '\n'.join(lines)


KNIGHTS_TEMPLATES = {
    'en': (
        'On an island, knights always tell the truth and knaves always lie.\n{statements}\nWho is a knight and who is a knave?',
        'Every person below is either a knight, who always tells the truth, or a knave, who always lies.\n{statements}\nDetermine each person\'s type.',
        'Solve the island puzzle: knights speak truly and knaves speak falsely.\n{statements}\nWhat is each person?',
        '{statements}\nGiven that knights tell the truth and knaves lie, classify everyone.',
    ),
    'tr': (
        'Bir adada şövalyeler her zaman doğruyu söyler, haydutlar her zaman yalan söyler.\n{statements}\nKim şövalye, kim haydut?',
        'Aşağıdaki herkes ya her zaman doğru söyleyen bir şövalye ya da her zaman yalan söyleyen bir hayduttur.\n{statements}\nHerkesin türünü belirle.',
        'Ada bulmacasını çöz: şövalyeler doğru, haydutlar yanlış konuşur.\n{statements}\nHer bir kişi nedir?',
        '{statements}\nŞövalyelerin doğru, haydutların yanlış konuştuğunu bilerek herkesi sınıflandır.',
    ),
}


def build_knights_knaves(rng, lang):
    while True:
        n = rng.randint(2, 4)
        people = tuple(chr(ord('A') + i) for i in range(n))
        statements = []
        for _ in range(rng.randint(n, n + 1)):
            speaker = rng.choice(people)
            kind = rng.choice(('self_knave', 'is_knave', 'is_knight', 'same', 'different', 'at_least_one_knave'))
            target = None if kind == 'self_knave' else rng.choice([p for p in people if p != speaker])
            statements.append((speaker, kind, target))
        solutions = solve_knights_knaves(people, statements)
        if len(solutions) == 1:
            break
    solution = solutions[0]
    answer = classify(lang, sorted(solution.items()))
    steps = []
    for bits in product((False, True), repeat=n):
        assignment = dict(zip(people, bits))
        checks = [(speaker, kind, target, _statement_holds(kind, assignment, speaker, target))
                  for speaker, kind, target in statements]
        failing = next((item for item in checks if assignment[item[0]] != item[3]), None)
        case = classify(lang, sorted(assignment.items()))
        if failing:
            speaker, kind, target, truth = failing
            claim = statements_text(lang, [(speaker, kind, target)])
            if lang == 'en':
                steps.append(f'{case}: {claim} is {"true" if truth else "false"}, but {speaker} is a {KIND[lang][0 if assignment[speaker] else 1]}; reject.')
            else:
                steps.append(f'{case}: {claim} ifadesi {"doğru" if truth else "yanlış"}, ancak {speaker} bir {KIND[lang][0 if assignment[speaker] else 1]}; bu durum elenir.')
        else:
            evaluations = ', '.join(f'{speaker}: {"true" if truth else "false"}' if lang == 'en'
                                    else f'{speaker}: {"doğru" if truth else "yanlış"}'
                                    for speaker, _, _, truth in checks)
            steps.append((f'{case}: statement values are {evaluations}; each matches its speaker, so this case works.'
                          if lang == 'en' else
                          f'{case}: ifadelerin değerleri {evaluations}; her biri konuşanın türüyle uyumlu, bu durum geçerlidir.'))
    text = statements_text(lang, statements)
    questions = [t.format(statements=text) for t in KNIGHTS_TEMPLATES[lang]]
    return {'key': (people, tuple(statements)), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Unique order in a row ----------------------------------------------------------------------------------

ORDER_NAMES = {
    'en': ('Ada', 'Ben', 'Cleo', 'Dana', 'Eli'),
    'tr': ('Ali', 'Bora', 'Ceren', 'Deniz', 'Ece'),
}


def solve_ordering(people, clues):
    solutions = []
    for order in permutations(people):
        position = {person: i for i, person in enumerate(order)}
        if all(_clue_holds(clue, position) for clue in clues):
            solutions.append(order)
    return solutions


def _clue_holds(clue, position):
    kind = clue[0]
    if kind == 'left':
        return position[clue[1]] < position[clue[2]]
    if kind == 'next':
        return abs(position[clue[1]] - position[clue[2]]) == 1
    if kind == 'not_first':
        return position[clue[1]] > 0
    if kind == 'not_last':
        return position[clue[1]] < len(position) - 1
    raise ValueError(f'unknown clue {kind!r}')


def clue_text(lang, clue):
    if clue[0] == 'left':
        return (f'{clue[1]} is somewhere to the left of {clue[2]}.' if lang == 'en'
                else f'{clue[1]}, {clue[2]}\'nin solunda bir yerde.')
    if clue[0] == 'next':
        return (f'{clue[1]} is immediately next to {clue[2]}.' if lang == 'en'
                else f'{clue[1]}, {clue[2]}\'nin hemen yanında.')
    if clue[0] == 'not_first':
        return f'{clue[1]} is not first.' if lang == 'en' else f'{clue[1]} ilk sırada değil.'
    return f'{clue[1]} is not last.' if lang == 'en' else f'{clue[1]} son sırada değil.'


ORDER_TEMPLATES = {
    'en': (
        '{k} people — {names} — sit in a row of {k} seats. From the clues, what is the order from left to right?\n{clues}',
        'Arrange {names} in a row using these clues, and give the order from left to right.\n{clues}',
        '{names} are seated side by side. Reading left to right, which order satisfies every clue?\n{clues}',
        'Find the only left-to-right seating order for {names}.\n{clues}',
    ),
    'tr': (
        '{k} kişi — {names} — {k} koltuklu bir sıraya oturuyor. İpuçlarına göre soldan sağa sıralama nedir?\n{clues}',
        '{names} kişilerini bir sıraya bu ipuçlarıyla yerleştir ve soldan sağa sıralamayı ver.\n{clues}',
        '{names} yan yana oturuyor. Soldan sağa hangi sıralama tüm ipuçlarını sağlar?\n{clues}',
        '{names} için tek soldan sağa oturma sırasını bul.\n{clues}',
    ),
}


def _clue_support(clue, people):
    """The orders that satisfy this clue; two clues state the same thing when these sets match."""
    return frozenset(order for order in permutations(people)
                     if _clue_holds(clue, {person: i for i, person in enumerate(order)}))


def _and_list(numbers, lang):
    if len(numbers) == 1:
        return str(numbers[0])
    conjunction = 'and' if lang == 'en' else 've'
    return ', '.join(str(number) for number in numbers[:-1]) + f' {conjunction} {numbers[-1]}'


def _idle_clues_line(lang, numbers):
    """One line for the clues that remove no order at all."""
    if lang == 'en':
        noun = 'Clue' if len(numbers) == 1 else 'Clues'
        verb = 'adds' if len(numbers) == 1 else 'add'
        return f'{noun} {_and_list(numbers, lang)} {verb} nothing new.'
    noun = 'ipucu' if len(numbers) == 1 else 'ipuçları'
    return f'{_and_list(numbers, lang)} numaralı {noun} yeni bir şey eklemez.'


def _ordering_steps(lang, people, clues):
    """Walk the clues in order, saying how many orders each removes and which seats it fixes."""
    remaining = list(permutations(people))
    fixed_before = set()
    steps = []
    idle = []
    for index, clue in enumerate(clues, 1):
        before = len(remaining)
        remaining = [order for order in remaining
                     if _clue_holds(clue, {person: i for i, person in enumerate(order)})]
        fixed = set()
        for seat in range(len(people)):
            holders = {order[seat] for order in remaining}
            if len(holders) == 1:
                fixed.add((next(iter(holders)), seat + 1))
        new_fixed = sorted(fixed - fixed_before, key=lambda item: item[1])
        fixed_before = fixed
        removed = before - len(remaining)
        if removed == 0:
            idle.append(index)
            continue
        if lang == 'en':
            step = f'Clue {index}: {clue_text(lang, clue)} This rules out {removed} of the {before} orders still possible.'
            if new_fixed:
                step += f' {" and ".join(f"{name} takes seat {seat}" for name, seat in new_fixed)}.'
        else:
            step = f'İpucu {index}: {clue_text(lang, clue)} Bu, geriye kalan {before} sıralamadan {removed} tanesini eler.'
            if new_fixed:
                step += f' {" ve ".join(f"{name} {seat}. koltuğa yerleşir" for name, seat in new_fixed)}.'
        steps.append(step)
    if idle:
        steps.append(_idle_clues_line(lang, idle))
    final = remaining[0]
    steps.append((f'Only one order is left: {", ".join(final)}.' if lang == 'en'
                  else f'Geriye tek sıralama kalır: {", ".join(final)}.'))
    return steps


def build_ordering(rng, lang):
    while True:
        k = rng.randint(3, 5)
        names = list(ORDER_NAMES[lang])
        people = tuple(rng.sample(names, k))
        truth = tuple(rng.sample(people, k))
        position = {person: i for i, person in enumerate(truth)}
        candidates = []
        for a, b in permutations(people, 2):
            if position[a] < position[b]:
                candidates.append(('left', a, b))
            if abs(position[a] - position[b]) == 1:
                candidates.append(('next', a, b))
        for person in people:
            if position[person] > 0:
                candidates.append(('not_first', person))
            if position[person] < k - 1:
                candidates.append(('not_last', person))
        clues = []
        supports = set()
        pool = list(candidates)
        rng.shuffle(pool)
        for clue in pool:
            support = _clue_support(clue, people)
            if support in supports:  # the same statement, perhaps with the two names swapped
                continue
            supports.add(support)
            clues.append(clue)
            solutions = solve_ordering(people, clues)
            if len(solutions) == 1:
                break
            if len(solutions) == 0:  # keep clues that are true of the intended order
                clues.pop()
                supports.discard(support)
        else:
            continue
        if solve_ordering(people, clues) == [truth]:
            break
    answer = ', '.join(truth)
    steps = _ordering_steps(lang, people, clues)
    clue_lines = '\n'.join(f'- {clue_text(lang, clue)}' for clue in clues)
    questions = [t.format(k=k, names=', '.join(people), clues=clue_lines) for t in ORDER_TEMPLATES[lang]]
    return {'key': (people, tuple(clues)), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Syllogisms by finite set-model enumeration -------------------------------------------------------------

CATEGORIES = ('A', 'B', 'C')
NOUNS = {
    'en': {'A': 'birds', 'B': 'animals', 'C': 'pets'},
    'tr': {'A': 'kuşlar', 'B': 'hayvanlar', 'C': 'evcil hayvanlar'},
}
UNIVERSE = 3


def _relation_holds(relation, sets):
    quantifier, left, right = relation
    a, b = sets[left], sets[right]
    if quantifier == 'all':
        return a <= b
    if quantifier == 'no':
        return not (a & b)
    if quantifier == 'some':
        return bool(a & b)
    raise ValueError(f'unknown quantifier {quantifier!r}')


def _set_model(cells):
    return {name: frozenset(i for i, bits in enumerate(cells) if bits >> i_bit & 1)
            for name, i_bit in zip(CATEGORIES, range(3))}


def syllogism_models(premises):
    models = []
    for cells in product(range(2 ** len(CATEGORIES)), repeat=UNIVERSE):
        sets = _set_model(cells)
        if all(_relation_holds(relation, sets) for relation in premises):
            models.append(sets)
    return models


def _model_text(sets):
    """A set model over the elements x1..x3, written as one line of named sets."""
    return '; '.join(f'{name} = {{' + ', '.join(f'x{i + 1}' for i in sorted(sets[name])) + '}'
                     for name in CATEGORIES)


def _syllogism_steps(lang, premises, conclusion, valid):
    """The premises' models, a concrete counterexample for an invalid form, and the named relation that holds."""
    models = syllogism_models(premises)
    nouns = NOUNS[lang]
    quantifier, left, right = conclusion
    failing = next((sets for sets in models if not _relation_holds(conclusion, sets)), None)
    if lang == 'en':
        steps = ['A model of the premises over the elements x1, x2, x3: ' + _model_text(models[0]) + '.']
        if valid:
            steps.append(f'Enumerating all {len(models)} models that satisfy the premises, each one also satisfies '
                         f'the conclusion.')
            if quantifier == 'all':
                steps.append(f'In every model the {nouns[left]} lie inside the {nouns[right]}, so all {nouns[left]} '
                             f'are {nouns[right]}.')
            elif quantifier == 'no':
                steps.append(f'In every model the {nouns[left]} and the {nouns[right]} share no element.')
            else:
                steps.append(f'In every model the {nouns[left]} and the {nouns[right]} overlap in at least one element.')
            steps.append('Since every model of the premises makes the conclusion true, the argument is valid.')
        else:
            steps.append('A counterexample that satisfies the premises but not the conclusion: '
                         + _model_text(failing) + '.')
            if quantifier == 'all':
                missing = ', '.join(f'x{i + 1}' for i in sorted(failing[left] - failing[right]))
                steps.append(f'Here {missing} is among the {nouns[left]} but not the {nouns[right]}, so not all '
                             f'{nouns[left]} are {nouns[right]}.')
            elif quantifier == 'no':
                shared = ', '.join(f'x{i + 1}' for i in sorted(failing[left] & failing[right]))
                steps.append(f'Here {shared} is both among the {nouns[left]} and the {nouns[right]}, so the two '
                             f'groups are not disjoint.')
            else:
                steps.append(f'Here the {nouns[left]} and the {nouns[right]} share no element, so it is false that '
                             f'some {nouns[left]} are {nouns[right]}.')
            steps.append('One model of the premises makes the conclusion false, so the conclusion does not follow.')
    else:
        steps = ['x1, x2, x3 elemanları üzerinde öncülleri sağlayan bir model: ' + _model_text(models[0]) + '.']
        if valid:
            steps.append(f'Öncülleri sağlayan {len(models)} modelin hepsi tek tek denendiğinde sonucu da sağlar.')
            if quantifier == 'all':
                steps.append(f'Her modelde {nouns[left]}, {nouns[right]} kümesinin içinde kalır; yani tüm '
                             f'{nouns[left]} {nouns[right]}dir.')
            elif quantifier == 'no':
                steps.append(f'Her modelde {nouns[left]} ile {nouns[right]} ortak eleman içermez.')
            else:
                steps.append(f'Her modelde {nouns[left]} ile {nouns[right]} en az bir eleman paylaşır.')
            steps.append('Öncüllerin her modeli sonucu doğru yaptığı için argüman geçerlidir.')
        else:
            steps.append('Öncülleri sağlayıp sonucu sağlamayan bir karşı örnek: ' + _model_text(failing) + '.')
            if quantifier == 'all':
                missing = ', '.join(f'x{i + 1}' for i in sorted(failing[left] - failing[right]))
                steps.append(f'Bu modelde {missing} {nouns[left]} içinde, {nouns[right]} içinde değil; yani tüm '
                             f'{nouns[left]} {nouns[right]} değildir.')
            elif quantifier == 'no':
                shared = ', '.join(f'x{i + 1}' for i in sorted(failing[left] & failing[right]))
                steps.append(f'Bu modelde {shared} hem {nouns[left]} hem {nouns[right]} içinde; yani bu iki küme '
                             f'ayrık değildir.')
            else:
                steps.append(f'Bu modelde {nouns[left]} ile {nouns[right]} kesişmez; yani bazı {nouns[left]} '
                             f'{nouns[right]}dir önermesi yanlıştır.')
            steps.append('Öncüllerin bir modeli sonucu yanlışladığı için sonuç çıkmaz.')
    return steps


def solve_syllogism(premises, conclusion):
    """(satisfiable, valid). Valid only when every premise model satisfies the conclusion."""
    models = syllogism_models(premises)
    return bool(models), bool(models) and all(_relation_holds(conclusion, sets) for sets in models)


_VOICELESS = set('pçtkfsşh')


def _copula(word):
    """Turkish 'is' suffix with vowel harmony and consonant assimilation."""
    vowels = [c for c in word.lower() if c in 'aıoueiöü']
    last = vowels[-1] if vowels else 'a'
    tail = {'a': 'dır', 'ı': 'dır', 'e': 'dir', 'i': 'dir', 'o': 'dur', 'u': 'dur', 'ö': 'dür', 'ü': 'dür'}[last]
    return tail.replace('d', 't') if word.lower()[-1] in _VOICELESS else tail


def relation_text(lang, relation):
    quantifier, left, right = relation
    left, right = NOUNS[lang][left], NOUNS[lang][right]
    if lang == 'en':
        return {'all': f'All {left} are {right}.', 'no': f'No {left} are {right}.',
                'some': f'Some {left} are {right}.'}[quantifier]
    if quantifier == 'all':
        return f'Tüm {left} {right}{_copula(right)}.'
    if quantifier == 'no':
        return f'{left.capitalize()} ile {right} arasında hiçbir ortak yoktur.'
    return f'Bazı {left} {right}{_copula(right)}.'


SYLLOGISM_TEMPLATES = {
    'en': (
        '{premises}\nDoes the conclusion follow necessarily? Conclusion: {conclusion} Answer yes or no.',
        'Consider these premises:\n{premises}\nConclusion: {conclusion}\nIs the argument valid? Answer yes or no.',
        'Test the argument and answer yes or no.\n{premises}\nTherefore, {conclusion}',
        '{premises}\nMust it be that {conclusion_lower} Answer yes or no.',
    ),
    'tr': (
        '{premises}\nSonuç zorunlu olarak çıkar mı? Sonuç: {conclusion} Evet ya da hayır yaz.',
        'Şu öncülleri ele al:\n{premises}\nSonuç: {conclusion}\nArgüman geçerli mi? Evet ya da hayır yaz.',
        'Argümanı sına ve evet ya da hayır yaz.\n{premises}\nDolayısıyla, {conclusion}',
        '{premises}\n{conclusion} olması zorunlu mu? Evet ya da hayır yaz.',
    ),
}


def build_syllogism(rng, lang):
    while True:
        relations = []
        pairs = list(combinations(CATEGORIES, 2))
        for left, right in rng.sample(pairs, 2):
            quantifier = rng.choice(('all', 'no', 'some'))
            if rng.random() < 0.5:
                left, right = right, left
            relations.append((quantifier, left, right))
        left, right = rng.choice(pairs)
        conclusion = (rng.choice(('all', 'no', 'some')), left, right)
        satisfiable, valid = solve_syllogism(relations, conclusion)
        if satisfiable and conclusion not in relations:
            break
    premises = '\n'.join('- ' + relation_text(lang, r) for r in relations)
    conclusion_text = relation_text(lang, conclusion)
    answer = ('Yes' if valid else 'No') if lang == 'en' else ('Evet' if valid else 'Hayır')
    steps = _syllogism_steps(lang, relations, conclusion, valid)
    lower = conclusion_text[0].lower() + conclusion_text[1:]
    questions = [t.format(premises=premises, conclusion=conclusion_text, conclusion_lower=lower)
                 for t in SYLLOGISM_TEMPLATES[lang]]
    return {'key': (tuple(relations), conclusion), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Truth tables, implications and contrapositives ---------------------------------------------------------

BOOL_NAME = {'en': 'True', 'tr': 'Doğru'}
BOOL_VALUE = {'en': 'True', 'tr': 'Doğru'}
BOOL_FALSE = {'en': 'False', 'tr': 'Yanlış'}


def _bool_table(expression):
    """Truth value of a two-variable Boolean expression over all four inputs."""
    out = {}
    for p, q in product((False, True), repeat=2):
        out[(p, q)] = bool(expression(p, q))
    return out


def _truth_table_text(lang, table):
    rows = []
    for (p, q), value in table.items():
        words = (BOOL_NAME[lang], BOOL_NAME[lang]) if lang == 'en' else ('Doğru', 'Yanlış')
        cells = (words[0] if p else words[1], words[0] if q else words[1], words[0] if value else words[1])
        rows.append(f'{"P":<6}{"Q":<6}->  {cells[0]:<6}{cells[1]:<6}{cells[2]:<6}'.replace('-> ', ''))
    return '\n'.join(rows)


PROPOSITION_TEMPLATES = {
    'en': (
        'Build the truth table of {expr} for all four values of P and Q. For which rows is it true?',
        'For the formula {expr}, list the truth value on every row of a two-variable truth table.',
        'Evaluate {expr} over the four assignments of P and Q and state its truth table.',
        'What does the truth table of {expr} look like? Give every row.',
    ),
    'tr': (
        "{expr} ifadesinin P ve Q'nun dört değeri için doğruluk tablosunu kur. Hangisinde doğrudur?",
        "{expr} formülünün iki değişkenli doğruluk tablosunda her satırdaki değerini listele.",
        "{expr} ifadesini P ve Q'nun dört ataması üzerinde değerlendir ve doğruluk tablosunu ver.",
        "{expr} ifadesinin doğruluk tablosu nasıldır? Her satırı ver.",
    ),
}

PROPOSITION_FORMS = (
    ('P and Q', 'P ve Q', lambda p, q: p and q),
    ('P or Q', 'P veya Q', lambda p, q: p or q),
    ('P implies Q', 'P ise Q', lambda p, q: (not p) or q),
    ('P iff Q', 'P ancak ve ancak Q', lambda p, q: p == q),
    ('not P or Q', 'değil P veya Q', lambda p, q: (not p) or q),
    ('not (P and Q)', 'değil (P ve Q)', lambda p, q: not (p and q)),
    ('(P or Q) and not (P and Q)', '(P veya Q) ve değil (P ve Q)', lambda p, q: (p or q) and not (p and q)),
    ('(P implies Q) and not Q', '(P ise Q) ve değil Q', lambda p, q: ((not p) or q) and not q),
)

IMPLICATIONS = (
    ('cats', {'en': 'All cats are mammals.', 'tr': 'Bütün kediler memelidir.'},
     {'en': 'If it is a cat, then it is a mammal.', 'tr': 'Bir şey kedi ise memelidir.'}),
    ('squares', {'en': 'Every square is a rectangle.', 'tr': 'Her kare bir dikdörtgendir.'},
     {'en': 'If it is a square, then it is a rectangle.', 'tr': 'Bir şey kare ise dikdörtgendir.'}),
)


def _truth_answer(lang, table):
    rows = []
    for (p, q), value in table.items():
        rows.append('(%s=%s, %s=%s) -> %s' % (
            'P', BOOL_VALUE[lang] if p else BOOL_FALSE[lang],
            'Q', BOOL_VALUE[lang] if q else BOOL_FALSE[lang],
            BOOL_VALUE[lang] if value else BOOL_FALSE[lang]))
    return '; '.join(rows)


def _row_text(lang, p, q, value):
    return '(P=%s, Q=%s) -> %s' % (
        BOOL_VALUE[lang] if p else BOOL_FALSE[lang],
        BOOL_VALUE[lang] if q else BOOL_FALSE[lang],
        BOOL_VALUE[lang] if value else BOOL_FALSE[lang])


def _proposition_steps(lang, table, expression, equivalence):
    """The truth-table rows, or the named equivalence applied to the implication and its contrapositive."""
    en = lang == 'en'
    steps = []
    if equivalence == 'contrapositive':
        steps.append(('Write the conditional as not-Q implies not-P, its contrapositive.' if en
                      else 'Koşullu önermeyi ters çevirimi olan değil Q ise değil P biçiminde yaz.'))
        p_ref, q_ref = 'P', 'Q'
        table_rows = [
            f'{p_ref}={BOOL_VALUE[lang] if p else BOOL_FALSE[lang]}, {q_ref}={BOOL_VALUE[lang] if q else BOOL_FALSE[lang]}: '
            f'{"not Q implies not P" if en else "değil Q ise değil P"} = {BOOL_VALUE[lang] if v else BOOL_FALSE[lang]}.'
            for (p, q), v in table.items()]
        steps.append(('Evaluate the contrapositive row by row: ' if en
                      else 'Ters çevirimi satır satır değerlendir: ') + ' '.join(table_rows))
        steps.append(('The conditional and its contrapositive agree on all four rows, so they are logically '
                      'equivalent.' if en else 'Koşullu önerme ve ters çevirimi dört satırda da aynı sonucu verir; '
                      'yani mantıksal olarak eşdeğerdir.'))
        return steps
    rows = ' '.join(_row_text(lang, p, q, v) for (p, q), v in table.items())
    steps.append(('Evaluate {expr} on all four rows of the table: ' if en
                  else '{expr} ifadesini tablonun dört satırında değerlendir: ').replace('{expr}', expression)
                 + rows)
    if expression in ('P and Q', 'P ve Q'):
        rule = ('The table matches conjunction: true only on the row where both P and Q are true.' if en
                else 'Tablo "ve" bağlacıyla örtüşür: yalnızca P ile Q ikisi de doğruyken doğrudur.')
    elif expression in ('P or Q', 'P veya Q'):
        rule = ('The table matches disjunction: false only on the row where both P and Q are false.' if en
                else 'Tablo "veya" bağlacıyla örtüşür: yalnızca P ile Q ikisi de yanlışken yanlıştır.')
    elif expression in ('not (P and Q)', 'değil (P ve Q)'):
        rule = ("De Morgan: not (P and Q) equals not-P or not-Q, which is false only when both P and Q are true."
                if en else 'De Morgan: değil (P ve Q), değil P veya değil Q ile aynıdır; yalnızca P ile Q ikisi de '
                           'doğruyken yanlıştır.')
    elif expression in ('P iff Q', 'P ancak ve ancak Q'):
        rule = ('The table is true exactly when P and Q share the same value.' if en
                else 'Tablo, tam olarak P ile Q aynı değeri paylaştığında doğrudur.')
    elif expression in ('P implies Q', 'P ise Q'):
        rule = ('An implication is false only on the row where P is true and Q is false.' if en
                else 'Bir gerektirme yalnızca P doğru ve Q yanlışken yanlıştır.')
    else:
        rule = ('The rows where the expression is true follow from evaluating each connective on the shared '
                'rows.' if en else 'İfadenin doğru olduğu satırlar, her bağlacın aynı satırlarda değerlendirilmesinden '
                                   'çıkar.')
    steps.append(rule)
    return steps


def build_proposition(rng, lang):
    if rng.random() < 0.5:
        form, turkish, fn = rng.choice(PROPOSITION_FORMS)
        expr = form if lang == 'en' else turkish
        table = _bool_table(fn)
        answer = _truth_answer(lang, table)
        steps = _proposition_steps(lang, table, expr, None)
        key = (expr, 'table')
    else:
        code, statement_by_lang, conditional_by_lang = rng.choice(IMPLICATIONS)
        lead = conditional_by_lang[lang]
        table = {}
        for p, q in product((False, True), repeat=2):
            table[(p, q)] = (not q) <= (not p)
        answer = _truth_answer(lang, table)
        steps = _proposition_steps(lang, table, lead, 'contrapositive')
        questions = [
            (f'{lead} Write out the truth table of the statement and its contrapositive over the two '
             f'propositions.' if lang == 'en' else
             f'{lead} İfadenin ve tersinin iki önerme üzerindeki doğruluk tablosunu yaz.'),
            (f'{lead} Is the conditional equivalent to its contrapositive? Give the truth table.' if lang == 'en'
             else f'{lead} Koşullu önerme tersiyle eşdeğer mi? Doğruluk tablosunu ver.'),
            (f'{lead} Compare the conditional with its contrapositive row by row.' if lang == 'en'
             else f'{lead} Koşullu önermeyi tersiyle satır satır karşılaştır.'),
            (f'{lead} Build the truth table of the conditional and name the equivalent form.' if lang == 'en'
             else f'{lead} Koşullu önermenin doğruluk tablosunu kur ve eşdeğerini söyle.'),
        ]
        return {'key': (code, 'implication'), 'questions': questions, 'answer': answer, 'steps': steps,
                'reasoning': '\n'.join(steps)}

    questions = [t.format(expr=expr) for t in PROPOSITION_TEMPLATES[lang]]
    return {'key': key, 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Linear equations and 2x2 systems ----------------------------------------------------------------------

EQ_TEMPLATES = {
    'en': (
        'Solve for x: {equation}',
        'Find the value of x: {equation}',
        '{equation} What is x?',
        'Solve the equation {equation}',
    ),
    'tr': (
        'x için çöz: {equation}',
        'x\'in değerini bul: {equation}',
        '{equation} x kaçtır?',
        '{equation} denklemini çöz',
    ),
}
SYSTEM_TEMPLATES = {
    'en': (
        'Solve the system:\n{a}\n{b}',
        'Find x and y:\n{a}\n{b}',
        'Solve the simultaneous equations:\n{a}\n{b}',
        'What is the solution to this system?\n{a}\n{b}',
    ),
    'tr': (
        'Sistemi çöz:\n{a}\n{b}',
        'x ve y\'yi bul:\n{a}\n{b}',
        'Doğrusal denklem sistemini çöz:\n{a}\n{b}',
        'Bu sistemin çözümü nedir?\n{a}\n{b}',
    ),
}


def _linear_text(coef, const, variable='x'):
    return f'{coef}{variable} + {const}' if const >= 0 else f'{coef}{variable} - {-const}'


def solve_linear(a, b):
    """Exactly one root of a*x + b = 0, as a Fraction."""
    return Fraction(-b, a)


def solve_system(a, b, c, d, e, f):
    """Cramer's rule on [a b; d e][x; y] = [c; f]; None when the determinant vanishes."""
    determinant = a * e - b * d
    if determinant == 0:
        return None
    return Fraction(c * e - b * f, determinant), Fraction(a * f - c * d, determinant)


_DATIVE = {1: "'e", 2: "'ye", 3: "'e", 4: "'e", 5: "'e", 6: "'ya", 7: "'ye", 8: "'e",
           9: "'a", 10: "'a", 11: "'e", 12: "'e"}
_VOWELS = 'aıoueiöü'


def _term(coef, variable):
    """A signed term, dropping a coefficient of one."""
    magnitude = '' if abs(coef) == 1 else str(abs(coef))
    return ('+' if coef >= 0 else '-', magnitude + variable)


def _signed_sum(parts):
    """Join ('+' or '-', body) pairs as a readable arithmetic expression."""
    text = ''
    for index, (sign, body) in enumerate(parts):
        if index == 0:
            text = ('' if sign == '+' else '-') + body
        else:
            text += f' {sign} {body}'
    return text


def _linear_steps(lang, a, b, x_value):
    total = a * x_value + b
    if lang == 'en':
        move = (f'Subtract {b} from both sides' if b >= 0 else f'Add {-b} to both sides')
        check = _signed_sum([('+', f'{a}({x_value})'), ('+' if b >= 0 else '-', str(abs(b)))])
        return [
            f'Start with {_linear_text(a, b)} = {total}.',
            f'{move}: {a}x = {total - b}.',
            f'Divide both sides by {a}: x = {x_value}.',
            f'Check by substitution: {check} = {total}, which matches the right side.',
        ]
    move = (f'{b} sayısını iki taraftan çıkar' if b >= 0 else f'{-b} sayısını iki tarafa ekle')
    check = _signed_sum([('+', f'{a}({x_value})'), ('+' if b >= 0 else '-', str(abs(b)))])
    return [
        f'{_linear_text(a, b)} = {total} denklemiyle başla.',
        f'{move}: {a}x = {total - b}.',
        f'İki tarafı da {a}{_DATIVE[a]} böl: x = {x_value}.',
        f'Yerine koyarak kontrol et: {check} = {total}, sağ tarafı verir.',
    ]


def _system_steps(lang, a, b, c, d, e, f, x, y):
    determinant = a * e - b * d
    first = f'{_signed_sum([_term(a, "x"), _term(b, "y")])} = {c}'
    second = f'{_signed_sum([_term(d, "x"), _term(e, "y")])} = {f}'
    first_scaled = _signed_sum([('+', f'{a * d}x'), _term(b * d, 'y')])
    second_scaled = _signed_sum([('+', f'{a * d}x'), _term(a * e, 'y')])
    reduced = _signed_sum([_term(determinant, 'y')])
    substituted = _signed_sum([_term(a, 'x'), _term(b * y, '')])
    check_parts = [('+', f'{d}({x})')]
    if e * y:
        check_parts.append(('+' if e * y > 0 else '-', f'{abs(e)}({y})'))
    check = _signed_sum(check_parts)
    if lang == 'en':
        if y == 0:
            substitution = f'Substitute y = 0 into the first equation: {first}, so x = {x}.'
        else:
            substitution = (f'Substitute y = {y} into the first equation: {first}, which becomes '
                            f'{substituted} = {c}, so x = {x}.')
        return [
            f'Multiply the first equation by {d} and the second by {a}: {first_scaled} = {c * d} and '
            f'{second_scaled} = {f * a}.',
            f'Subtract the first result from the second: {reduced} = {a * f - c * d}, so y = {y}.',
            substitution,
            f'Check in {second}: {check} = {f}, which matches the right side.',
        ]
    if y == 0:
        substitution = f'İlk denklemde y = 0 yerine koy: {first}, buradan x = {x}.'
    else:
        substitution = (f'İlk denklemde y = {y} yerine koy: {first}, bu da {substituted} = {c} olur, '
                        f'buradan x = {x}.')
    return [
        f'Birinci denklemi {d} ile, ikinciyi {a} ile çarp: {first_scaled} = {c * d} ve '
        f'{second_scaled} = {f * a}.',
        f'İkinci sonuçtan birinciyi çıkar: {reduced} = {a * f - c * d}, yani y = {y}.',
        substitution,
        f'{second} denkleminde kontrol et: {check} = {f}, denklem sağlanır.',
    ]


def build_equations(rng, lang):
    if rng.random() < 0.6:
        while True:
            a = rng.randint(2, 12)
            b = rng.randint(-20, 20)
            x = rng.randint(-9, 9)
            if x == 0:
                continue
            equation = f'{_linear_text(a, b)} = {a * x + b}'
            xs = sympy.Symbol('x')
            if sympy.solve(sympy.Eq(a * xs + b, a * x + b), xs) == [sympy.Integer(x)]:
                break
        answer = number_text(Fraction(x))
        steps = _linear_steps(lang, a, b, x)
        questions = [t.format(equation=equation) for t in EQ_TEMPLATES[lang]]
        return {'key': ('linear', a, b, x), 'questions': questions, 'answer': answer, 'steps': steps,
                'reasoning': '\n'.join(steps)}

    while True:
        a, d = rng.randint(1, 6), rng.randint(1, 6)
        nonzero = tuple(n for n in range(-5, 6) if n)
        b, e = rng.choice(nonzero), rng.choice(nonzero)
        if a * e - b * d == 0:
            continue
        x, y = rng.randint(-5, 5), rng.randint(-5, 5)
        c, f = a * x + b * y, d * x + e * y
        solved = solve_system(a, b, c, d, e, f)
        if solved == (Fraction(x), Fraction(y)):
            break
    first = _signed_sum([_term(a, 'x'), _term(b, 'y')]) + f' = {c}'
    second = _signed_sum([_term(d, 'x'), _term(e, 'y')]) + f' = {f}'
    answer = f'x = {x}, y = {y}'
    steps = _system_steps(lang, a, b, c, d, e, f, x, y)
    questions = [t.format(a=first, b=second) for t in SYSTEM_TEMPLATES[lang]]
    return {'key': ('system', a, b, c, d, e, f), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Calculus with SymPy -----------------------------------------------------------------------------------

CALC_TEMPLATES = {
    'en': ('{prompt}', '{prompt} Show the value.', '{prompt} Give the exact answer.', 'Work this out: {prompt}'),
    'tr': ('{prompt}', '{prompt} Değeri göster.', '{prompt} Kesin cevabı ver.', 'Bunu hesapla: {prompt}'),
}


def _derivative_steps(lang, coef, power, base, const):
    middle = coef * power
    if lang == 'en':
        return [
            f'Apply the power rule d/dx(x^{power}) = {power}x^{power - 1} to the leading term: its derivative is '
            f'{middle}x^{power - 1}.',
            f'The linear term {base}x differentiates to {base} and the constant {const} differentiates to 0.',
            f'Add the term derivatives: {middle}x^{power - 1}' + (f' + {base}' if base else '') + '.',
        ]
    return [
        f'Kuvvet kuralını d/dx(x^{power}) = {power}x^{power - 1} baştaki terime uygula: türevi '
        f'{middle}x^{power - 1} olur.',
        f'Doğrusal {base}x teriminin türevi {base}, {const} sabitinin türevi 0 olur.',
        f'Terim türevlerini topla: {middle}x^{power - 1}' + (f' + {base}' if base else '') + '.',
    ]


def _integral_steps(lang, coef, power):
    new_power = power + 1
    fraction = Fraction(coef, new_power)
    coefficient = number_text(fraction)
    if lang == 'en':
        return [
            f'Apply the power rule for integrals: raise the exponent {power} by one to {new_power}.',
            f'Divide the coefficient {coef} by the new exponent {new_power} to get {coefficient} x^{new_power}.',
            'Add the constant C, since every antiderivative differs only by a constant.',
        ]
    return [
        f'İntegralde kuvvet kuralını uygula: {power} olan üssü bir artırıp {new_power} yap.',
        f'{coef} katsayısını yeni üs {new_power} sayısına bölerek {coefficient} x^{new_power} elde et.',
        'Her ilkel fonksiyon yalnızca sabit kadar farklı olduğu için C sabitini ekle.',
    ]


def _limit_steps(lang, samples):
    pairs = ', '.join(f'{value} -> {result}' for value, result in samples)
    if lang == 'en':
        return [
            'Use the standard limit sin(x)/x -> 1 as x -> 0.',
            f'Approaching from both sides gives {pairs}.',
            'Both sides approach the same value, so the limit is 1.',
        ]
    return [
        'Standart limiti kullan: x -> 0 iken sin(x)/x -> 1.',
        f'Her iki taraftan yaklaşınca değerler şöyle: {pairs}.',
        'İki taraf da aynı değere yaklaştığı için limit 1 olur.',
    ]


def _calculus_prompt(rng, lang):
    x = sympy.Symbol('x')
    kind = rng.choice(('derivative', 'integral', 'limit'))
    if kind == 'derivative':
        coef = rng.randint(1, 5)
        power = rng.randint(2, 5)
        base = rng.randint(1, 4)
        const = rng.randint(-5, 5)
        expr = coef * x ** power + base * x + const
        derivative = sympy.diff(expr, x)
        answer = expr_text(derivative)
        prompt = ((f'Differentiate {expr_text(expr)} with respect to x.' if lang == 'en'
                   else f'{expr_text(expr)} ifadesinin x\'e göre türevini al.'))
        steps = _derivative_steps(lang, coef, power, base, const)
        return ('derivative', expr, derivative, None), prompt, answer, steps
    if kind == 'integral':
        coef = rng.randint(1, 5)
        power = rng.randint(1, 4)
        expr = coef * x ** power
        integral = sympy.integrate(expr, x)
        answer = expr_text(integral) + ' + C'
        prompt = ((f'Find the indefinite integral of {expr_text(expr)} with respect to x.' if lang == 'en'
                   else f'{expr_text(expr)} ifadesinin x\'e göre belirsiz integralini bul.'))
        steps = _integral_steps(lang, coef, power)
        return ('integral', expr, integral, None), prompt, answer, steps
    expr = sympy.sin(x) / x
    limit = sympy.limit(expr, x, 0)
    answer = expr_text(limit)
    prompt = (('Evaluate the limit of sin(x)/x as x approaches 0.' if lang == 'en'
               else 'sin(x)/x ifadesinin x sıfıra yaklaşırken limitini hesapla.'))
    samples = []
    for value in (0.1, -0.1, 0.01):
        numeric = float(sympy.N(expr.subs(x, sympy.Float(value, 15))))
        samples.append((value, round(numeric, 6)))
    steps = _limit_steps(lang, samples)
    return ('limit', expr, limit, None), prompt, answer, steps


def finite_difference_ok(expr, answer, rng):
    """The answer's derivative matches central finite differences of expr at three random points."""
    x = sympy.Symbol('x')
    function = sympy.lambdify(x, expr, 'math')
    candidate = sympy.lambdify(x, sympy.sympify(answer.replace('^', '**'), locals={'x': x}), 'math')
    for _ in range(3):
        point = rng.uniform(-2.0, 2.0)
        step = 1e-6
        slope = (function(point + step) - function(point - step)) / (2 * step)
        if abs(slope - candidate(point)) > 1e-4 * max(1.0, abs(slope), abs(candidate(point))):
            return False
    return True


def _antiderivative_ok(expr, answer, rng):
    """Check an indefinite-integral answer, ignoring its arbitrary constant C."""
    x = next(iter(expr.free_symbols))
    parsed = sympy.sympify(answer.replace('^', '**'), locals={'x': x})
    return finite_difference_ok(parsed, expr_text(expr), rng)


def simpson_check(expr, antiderivative, low, high, intervals=1000):
    """Simpson's rule on expr equals F(high) - F(low) for the proposed antiderivative."""
    x = sympy.Symbol('x')
    function = sympy.lambdify(x, expr, 'math')
    original = sympy.lambdify(x, antiderivative, 'math')
    step = (high - low) / intervals
    total = function(low) + function(high)
    for index in range(1, intervals):
        weight = 4 if index % 2 else 2
        total += weight * function(low + index * step)
    numeric = total * step / 3
    exact = original(high) - original(low)
    return abs(numeric - exact) <= 1e-4 * max(1.0, abs(exact))


def build_calculus(rng, lang):
    while True:
        key, prompt, answer, steps = _calculus_prompt(rng, lang)
        if key[0] == 'derivative':
            verified = finite_difference_ok(key[1], answer, rng)
        elif key[0] == 'integral':
            verified = (_antiderivative_ok(key[1], answer, rng)
                        and simpson_check(key[1], key[2], 1, 2))
        else:
            verified = key[2] == 1
        if verified:
            break
    questions = [t.format(prompt=prompt) for t in CALC_TEMPLATES[lang]]
    return {'key': (key[0], key[1], key[2]), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Number theory checked with exact integer arithmetic and SymPy ------------------------------------------

def _is_prime(n):
    if n < 2:
        return False
    return all(n % k for k in range(2, int(n ** 0.5) + 1))


NT_TEMPLATES = {
    'en': ('{prompt}', '{prompt} Show the answer.', '{prompt} Compute it exactly.', 'Work this out: {prompt}'),
    'tr': ('{prompt}', '{prompt} Cevabı göster.', '{prompt} Tam olarak hesapla.', 'Bunu hesapla: {prompt}'),
}


def _number_theory_prompt(rng, lang):
    kind = rng.choice(('gcd_lcm', 'mod', 'primes', 'factorial'))
    if kind == 'gcd_lcm':
        a, b = rng.randint(12, 200), rng.randint(12, 200)
        g = int(sympy.gcd(a, b))
        answer = number_text(g)
        prompt = (f'Find the greatest common divisor of {a} and {b}.' if lang == 'en'
                  else f'{a} ve {b} sayılarının en büyük ortak bölenini bul.')
        steps = [('Euclid\'s algorithm: repeatedly replace the larger number by its remainder.' if lang == 'en'
                  else 'Öklid algoritması: büyük sayıyı kalanıyla değiştir.')]
        key = ('gcd', a, b)
    elif kind == 'mod':
        base, exp, mod = rng.randint(2, 9), rng.randint(2, 20), rng.randint(7, 31)
        result = pow(base, exp, mod)
        answer = number_text(result)
        prompt = (f'What is {base}^{exp} mod {mod}?' if lang == 'en'
                  else f'{base}^{exp} sayısının {mod} ile bölümünden kalan kaçtır?')
        steps = [('Use modular exponentiation: square and reduce at each step.' if lang == 'en'
                  else 'Modüler üs alma kullan: her adımda kare al ve indirge.')]
        key = ('mod', base, exp, mod)
    elif kind == 'primes':
        low = rng.randint(10, 40)
        a, b = low, low + rng.randint(8, 25)
        primes = [p for p in range(a, b + 1) if _is_prime(p)]
        answer = ', '.join(map(str, primes))
        prompt = (f'List all prime numbers between {a} and {b}, inclusive.' if lang == 'en'
                  else f'{a} ile {b} arasındaki (dahil) tüm asal sayıları listele.')
        steps = [('Test each number for divisibility by primes up to its square root.' if lang == 'en'
                  else 'Her sayıyı kareköküne kadar olan asallara bölünüp bölünmediği için sına.')]
        key = ('primes', a, b)
    else:
        n = rng.randint(4, 7)
        value = int(sympy.factorial(n))
        answer = number_text(value)
        prompt = (f'Compute {n}! (n factorial).' if lang == 'en' else f'{n}! (n faktöriyel) değerini hesapla.')
        steps = [('Multiply all integers from 1 to %d.' % n if lang == 'en'
                  else '1\'den %d\'e kadar tüm tam sayıları çarp.' % n)]
        key = ('factorial', n)
    return key, prompt, answer, steps


def build_number_theory(rng, lang):
    while True:
        key, prompt, answer, steps = _number_theory_prompt(rng, lang)
        if key[0] == 'gcd':
            verified = str(sympy.gcd(key[1], key[2])) == answer
        elif key[0] == 'mod':
            verified = str(pow(key[1], key[2], key[3])) == answer
        elif key[0] == 'primes':
            verified = answer == ', '.join(str(p) for p in range(key[1], key[2] + 1) if _is_prime(p))
        else:
            verified = str(sympy.factorial(key[1])) == answer
        if verified:
            break
    questions = [t.format(prompt=prompt) for t in NT_TEMPLATES[lang]]
    return {'key': key, 'questions': questions, 'answer': answer, 'steps': steps, 'reasoning': '\n'.join(steps)}


# --- Exact counting and probability ------------------------------------------------------------------------

COUNT_TEMPLATES = {
    'en': ('{prompt}', '{prompt} Give the count.', '{prompt} Answer with an exact number.', 'Work this out: {prompt}'),
    'tr': ('{prompt}', '{prompt} Sayıyı ver.', '{prompt} Kesin bir sayı ile yanıtla.', 'Bunu hesapla: {prompt}'),
}


def _compositions(n, k):
    if k == 1:
        return [(n,)]
    out = []
    for first in range(n + 1):
        for rest in _compositions(n - first, k - 1):
            out.append((first,) + rest)
    return out


def _dice_sum_formula(dice, target):
    """Ways for dice six-sided dice to sum to target, by inclusion-exclusion over the upper cap."""
    total = 0
    for excluded in range(dice + 1):
        remaining = target - 6 * excluded - 1
        if remaining >= dice - 1:
            total += (-1) ** excluded * comb(dice, excluded) * comb(remaining, dice - 1)
    return total


def _arrangement_count(word):
    """Distinct orderings of the letters of a word, counted by extending each prefix."""
    counts = Counter(word)
    letters = tuple(counts)

    def extend(remaining):
        if remaining == 0:
            return 1
        total = 0
        for letter in letters:
            if counts[letter]:
                counts[letter] -= 1
                total += extend(remaining - 1)
                counts[letter] += 1
        return total

    return extend(len(word))


def _lattice_path_count(right, up):
    """Paths on a grid moving only right or up, counted step by step."""
    if right == 0 or up == 0:
        return 1
    return _lattice_path_count(right - 1, up) + _lattice_path_count(right, up - 1)


def _count_subsets(rng, lang):
    n, k = rng.randint(4, 10), rng.randint(1, 4)
    prompt = (f'How many {k}-element subsets does a set of {n} elements have?' if lang == 'en'
              else f'{n} elemanlı bir kümenin {k} elemanlı kaç alt kümesi vardır?')
    steps = [('Count unordered selections: C(%d, %d).' % (n, k) if lang == 'en'
              else 'Sırasız seçimleri say: C(%d, %d).' % (n, k))]
    return ('subsets', n, k), prompt, comb(n, k), steps


def _count_words(rng, lang):
    letters, length = rng.randint(2, 4), rng.randint(3, 5)
    prompt = (f'How many strings of length {length} can be made from an alphabet of {letters} letters, '
              f'with repetition allowed?' if lang == 'en'
              else f'{letters} harfli bir alfabeyle, harflerin tekrarına izin verilerek {length} uzunluğunda '
                   f'kaç dizi oluşturulabilir?')
    steps = [('Each of the %d positions has %d choices.' % (length, letters) if lang == 'en'
              else 'Konumların her biri için %d seçenek var.' % letters)]
    return ('words', letters, length), prompt, letters ** length, steps


def _count_compositions(rng, lang):
    n, k = rng.randint(3, 7), rng.randint(2, 4)
    prompt = (f'How many ways can the integer {n} be written as an ordered sum of {k} nonnegative integers?'
              if lang == 'en' else
              f'{n} tam sayısı {k} negatif olmayan tam sayının sıralı toplamı olarak kaç şekilde yazılabilir?')
    steps = [('Count ordered compositions with stars and bars: C(n + k - 1, k - 1).' if lang == 'en'
              else 'Yıldız ve çubuklarla sıralı ayrışımları say: C(n + k - 1, k - 1).')]
    return ('compositions', n, k), prompt, comb(n + k - 1, k - 1), steps


def _count_arrangements(rng, lang):
    words = {
        'en': ('BANANA', 'LETTER', 'BALLOON', 'SUCCESS', 'TATTOO', 'COFFEE', 'PEPPER', 'CANNON'),
        'tr': ('KELEBEK', 'KARANLIK', 'MERMER', 'PAPATYA', 'SALATA', 'HAVUÇ', 'LİMON', 'DOMATES'),
    }
    word = rng.choice(words[lang])
    counts = Counter(word)
    answer = factorial(len(word))
    for letter_count in counts.values():
        answer //= factorial(letter_count)
    prompt = (f'How many distinct arrangements can be made from the letters of {word}?' if lang == 'en'
              else f'{word} kelimesinin harfleriyle kaç farklı diziliş oluşturulabilir?')
    steps = [('Divide the factorial of the length by the factorials of the repeated letters.' if lang == 'en'
              else 'Uzunluğun faktöriyelini tekrar eden harflerin faktöriyellerine böl.')]
    return ('arrangements', word), prompt, answer, steps


def _count_committees(rng, lang):
    women, men = rng.randint(4, 6), rng.randint(5, 7)
    chosen_women, chosen_men = rng.randint(1, 2), rng.randint(1, 2)
    prompt = (f'A group has {women} women and {men} men. How many committees of {chosen_women} women and '
              f'{chosen_men} men can be formed?' if lang == 'en'
              else f'Bir grupta {women} kadın ve {men} erkek var. {chosen_women} kadın ve {chosen_men} '
                   f'erkekten oluşan kaç komite kurulabilir?')
    steps = [('Choose the women and the men independently, then multiply the counts.' if lang == 'en'
              else 'Kadınları ve erkekleri bağımsız seç, sonra sayıları çarp.')]
    return (('committees', women, men, chosen_women, chosen_men), prompt,
            comb(women, chosen_women) * comb(men, chosen_men), steps)


def _count_dice_sums(rng, lang):
    dice = rng.choice((2, 3))
    target = rng.randint(4, 10) if dice == 2 else rng.randint(7, 12)
    prompt = (f'A fair six-sided die is rolled {dice} times. In how many outcomes is the sum {target}?'
              if lang == 'en' else
              f'Adil bir altı yüzlü zar {dice} kez atılıyor. Toplamı {target} olan kaç sonuç vardır?')
    steps = [('Count the outcomes of the rolls whose values add up to the target.' if lang == 'en'
              else 'Değerleri hedefe eklenen atış sonuçlarını say.')]
    return (('dice_sums', dice, target), prompt, _dice_sum_formula(dice, target), steps)


def _count_card_hands(rng, lang):
    k = rng.randint(2, 5)
    prompt = (f'How many {k}-card hands can be dealt from a standard 52-card deck?' if lang == 'en'
              else f'Standart 52 kartlık bir desteden {k} kartlık kaç el dağıtılabilir?')
    steps = [('Order does not matter in a hand, so count C(52, %d).' % k if lang == 'en'
              else 'Elde sıra önemli değildir, C(52, %d) sayılır.' % k)]
    return ('card_hands', k), prompt, comb(52, k), steps


def _count_card_suit(rng, lang):
    k = rng.randint(2, 4)
    prompt = (f'How many {k}-card hands from a standard 52-card deck consist of cards from a single suit?'
              if lang == 'en' else
              f'Standart 52 kartlık bir desteden seçilen {k} kartlık ellerin kaçı tek bir takımdan oluşur?')
    steps = [('Pick a suit, then choose the cards within its 13 ranks.' if lang == 'en'
              else 'Bir takım seç, sonra o takımın 13 sırasından kartları seç.')]
    return ('card_suit', k), prompt, 4 * comb(13, k), steps


def _count_lattice_paths(rng, lang):
    right, up = rng.randint(1, 4), rng.randint(1, 4)
    prompt = (f'A walk starts at (0, 0) on a grid and moves only right or up. '
              f'How many paths end at ({right}, {up})?' if lang == 'en' else
              f'Bir ızgarada (0, 0) noktasından başlayan bir yürüyüş yalnızca sağa veya yukarı hareket ediyor. '
              f'({right}, {up}) noktasında biten kaç yol vardır?')
    steps = [('Every path has the same number of right and up steps; choose their positions.' if lang == 'en'
              else 'Her yol aynı sayıda sağ ve yukarı adım içerir; adımların yerlerini seç.')]
    return ('lattice_paths', right, up), prompt, comb(right + up, right), steps


def _count_multichoose(rng, lang):
    n, k = rng.randint(3, 6), rng.randint(2, 4)
    prompt = (f'How many ways can {k} identical items be chosen from {n} types when repetition is allowed '
              f'and order does not matter?' if lang == 'en' else
              f'{n} türden, tekrar seçmeye izin verilerek ve sıra gözetilmeksizin {k} özdeş eşya kaç farklı '
              f'şekilde seçilebilir?')
    steps = [('Count multisets with stars and bars: C(n + k - 1, k).' if lang == 'en'
              else 'Çoklu kümeleri yıldız ve çubuklarla say: C(n + k - 1, k).')]
    return ('multichoose', n, k), prompt, comb(n + k - 1, k), steps


def _count_permutations(rng, lang):
    n, k = rng.randint(4, 6), rng.randint(2, 3)
    prompt = (f'How many ordered arrangements of {k} items can be made from {n} distinct items?' if lang == 'en'
              else f'{n} farklı eşyadan seçilen {k} tanesinin kaç sıralı dizilişi vardır?')
    steps = [('Order matters here, so count P(%d, %d).' % (n, k) if lang == 'en'
              else 'Burada sıra önemlidir, P(%d, %d) sayılır.' % (n, k))]
    return ('permutations', n, k), prompt, perm(n, k), steps


def _count_binary_strings(rng, lang):
    n, k = rng.randint(4, 8), rng.randint(1, 3)
    prompt = (f'How many binary strings of length {n} contain exactly {k} ones?' if lang == 'en'
              else f'{n} uzunluğundaki ikili dizilerin kaçında tam olarak {k} tane 1 vardır?')
    steps = [('Choose which of the %d positions hold a one: C(%d, %d).' % (n, n, k) if lang == 'en'
              else '%d konumdan hangilerinin 1 tutacağını seç: C(%d, %d).' % (n, n, k))]
    return ('binary_strings', n, k), prompt, comb(n, k), steps


def _count_dice_total(rng, lang):
    dice = rng.randint(2, 4)
    prompt = (f'{dice} fair six-sided dice are rolled once each. How many different outcomes are possible?'
              if lang == 'en' else
              f'{dice} adet adil altı yüzlü zar bir kez atılıyor. Kaç farklı sonuç çıkabilir?')
    steps = [('Each die has 6 outcomes, and the dice are independent.' if lang == 'en'
              else 'Her zarın 6 sonucu var ve zarlar bağımsızdır.')]
    return ('dice_total', dice), prompt, 6 ** dice, steps


COUNT_BUILDERS = (
    _count_subsets, _count_words, _count_compositions, _count_arrangements, _count_committees,
    _count_dice_sums, _count_card_hands, _count_card_suit, _count_lattice_paths,
    _count_multichoose, _count_permutations, _count_binary_strings, _count_dice_total,
)


def _count_instance(rng, lang):
    return rng.choice(COUNT_BUILDERS)(rng, lang)


def _count_answer(key):
    """Independent recount of a counting instance by enumeration or a closed factorial formula."""
    kind = key[0]
    if kind == 'subsets':
        _, n, k = key
        return sum(1 for _ in combinations(range(n), k))
    if kind == 'words':
        _, letters, length = key
        return letters ** length
    if kind == 'compositions':
        _, n, k = key
        return len(_compositions(n, k))
    if kind == 'arrangements':
        return _arrangement_count(key[1])
    if kind == 'committees':
        _, women, men, chosen_women, chosen_men = key
        return (sum(1 for _ in combinations(range(women), chosen_women))
                * sum(1 for _ in combinations(range(men), chosen_men)))
    if kind == 'dice_sums':
        _, dice, target = key
        return sum(1 for roll in product(range(1, 7), repeat=dice) if sum(roll) == target)
    if kind == 'card_hands':
        _, k = key
        return factorial(52) // (factorial(k) * factorial(52 - k))
    if kind == 'card_suit':
        _, k = key
        return 4 * factorial(13) // (factorial(k) * factorial(13 - k))
    if kind == 'lattice_paths':
        _, right, up = key
        return _lattice_path_count(right, up)
    if kind == 'multichoose':
        _, n, k = key
        return sum(1 for _ in combinations_with_replacement(range(n), k))
    if kind == 'permutations':
        _, n, k = key
        return len(list(permutations(range(n), k)))
    if kind == 'binary_strings':
        _, n, k = key
        return sum(1 for bits in product((0, 1), repeat=n) if sum(bits) == k)
    if kind == 'dice_total':
        return 6 ** key[1]
    raise ValueError(f'unknown counting instance {kind!r}')


def build_counting(rng, lang):
    key, prompt, answer, steps = _count_instance(rng, lang)
    assert _count_answer(key) == answer, 'counting solver disagrees with its generator'
    questions = [t.format(prompt=prompt) for t in COUNT_TEMPLATES[lang]]
    return {'key': key, 'questions': questions, 'answer': str(answer), 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Arithmetic and geometric sequences checked by recurrence iteration -------------------------------------

SEQ_TEMPLATES = {
    'en': (
        '{terms} What is the next term of this {kind} sequence?',
        'Continue the {kind} sequence: {terms}',
        'Find the next number: {terms}',
        '{terms} This is an {kind} sequence; give the next term.',
    ),
    'tr': (
        '{terms} Bu {kind} dizinin bir sonraki terimi nedir?',
        '{kind} diziyi sürdür: {terms}',
        'Sıradaki sayıyı bul: {terms}',
        '{terms} Bu bir {kind} dizi; sıradaki terimi ver.',
    ),
}


def build_sequence(rng, lang):
    terms_count = rng.randint(4, 6)
    if rng.random() < 0.5:
        start = rng.randint(1, 15)
        step = rng.randint(2, 9)
        terms = [start + i * step for i in range(terms_count)]
        series = [start]
        for _ in range(terms_count):
            series.append(series[-1] + step)
        answer = str(series[-1])
        steps = [('Each term is %d more than the previous one, so add %d again.' % (step, step) if lang == 'en'
                  else 'Her terim öncekinden %d fazla; %d ekle.' % (step, step))]
        kind = 'arithmetic' if lang == 'en' else 'aritmetik'
    else:
        start = rng.randint(1, 4)
        ratio = rng.randint(2, 3)
        terms = [start * ratio ** i for i in range(terms_count)]
        series = [start]
        for _ in range(terms_count):
            series.append(series[-1] * ratio)
        answer = str(series[-1])
        steps = [('Each term is %d times the previous one, so multiply by %d.' % (ratio, ratio) if lang == 'en'
                  else 'Her terim öncekinin %d katı; %d ile çarp.' % (ratio, ratio))]
        kind = 'geometric' if lang == 'en' else 'geometrik'
    assert series[:terms_count] == terms and series[-1] == int(answer), 'sequence recurrence disagrees'
    rendered = ', '.join(map(str, terms))
    questions = [t.format(terms=rendered, kind=kind) for t in SEQ_TEMPLATES[lang]]
    return {'key': (kind, tuple(terms)), 'questions': questions, 'answer': answer,
            'steps': steps, 'reasoning': '\n'.join(steps)}


# --- Base conversion, checked by integer parsing ----------------------------------------------------------

def to_base(value, base):
    digits = '0123456789ABCDEF'
    if value == 0:
        return '0'
    out = []
    while value:
        value, rem = divmod(value, base)
        out.append(digits[rem])
    return ''.join(reversed(out))


BASE_TEMPLATES = {
    'en': (
        'Convert {source} in base {sb} to base {tb}.',
        'What is {source} (base {sb}) written in base {tb}?',
        'Express base-{sb} number {source} in base {tb}.',
        'Rewrite {source}_{sb} in base {tb}.',
    ),
    'tr': (
        '{source} sayısını {sb} tabanından {tb} tabanına çevir.',
        '{source} ({sb} tabanı) {tb} tabanında nasıl yazılır?',
        '{sb} tabanındaki {source} sayısını {tb} tabanında ifade et.',
        '{source}_{sb} ifadesini {tb} tabanında yeniden yaz.',
    ),
}


def parse_base(text, base):
    return int(text, base)


def build_base(rng, lang):
    sb, tb = rng.sample((2, 3, 5, 8, 16), 2)
    value = rng.randint(10, 400)
    source = to_base(value, sb)
    target = to_base(value, tb)
    assert parse_base(source, sb) == value and parse_base(target, tb) == value, 'base conversion disagrees'
    answer = target
    steps = [
        ('Base %d number %s has decimal value %d.' % (sb, source, value) if lang == 'en'
         else '%d tabanındaki %s sayısının onluk değeri %d.' % (sb, source, value)),
        ('Repeatedly divide %d by %d and read the remainders upwards.' % (value, tb) if lang == 'en'
         else '%d sayısını sürekli %d\'e böl ve kalanları yukarıdan oku.' % (value, tb)),
    ]
    questions = [t.format(source=source, sb=sb, tb=tb) for t in BASE_TEMPLATES[lang]]
    return {'key': (sb, tb, value), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Big-O by symbolic comparison as n -> oo ---------------------------------------------------------------

BIGO_TEMPLATES = {
    'en': (
        'A loop runs about {n} operations for an input of size n. Which complexity class is {expr} in?',
        'For input size n, {expr} comparisons are made. What is the Big-O class?',
        'Classify {expr} using Big-O notation as n grows.',
        'Give the Big-O class of {expr}.',
    ),
    'tr': (
        'Bir döngü, n boyutlu girdi için yaklaşık {n} işlem yapar. {expr} hangi karmaşıklık sınıfındadır?',
        'Girdi boyutu n için {expr} karşılaştırma yapılır. Big-O sınıfı nedir?',
        '{expr} ifadesini n büyürken Big-O notasyonuyla sınıflandır.',
        '{expr} ifadesinin Big-O sınıfını ver.',
    ),
}

BIGO_FORMS = (
    ('n^2 + 3n + 7', 'n**2 + 3*n + 7', 'O(n^2)'),
    ('2n + 5', '2*n + 5', 'O(n)'),
    ('n^2 + 2^n', 'n**2 + 2**n', 'O(2^n)'),
    ('3n^2 + 2n log n', '3*n**2 + 2*n*log(n)', 'O(n^2)'),
    ('n log n + n', 'n*log(n) + n', 'O(n log n)'),
    ('5n + 9', '5*n + 9', 'O(n)'),
    ('n^3 + n^2', 'n**3 + n**2', 'O(n^3)'),
    ('n(n - 1)/2', 'n*(n - 1)/2', 'O(n^2)'),
    ('2^n + n^3', '2**n + n**3', 'O(2^n)'),
    ('sqrt(n) + log n', 'sqrt(n) + log(n)', 'O(sqrt(n))'),
    ('3n log n + 500n', '3*n*log(n) + 500*n', 'O(n log n)'),
    ('1000n + n^2/50', '1000*n + n**2/50', 'O(n^2)'),
    ('50 log n + 7', '50*log(n) + 7', 'O(log n)'),
)

BIGO_CLASSES = (
    ('O(log n)', lambda n: sympy.log(n)),
    ('O(sqrt(n))', lambda n: sympy.sqrt(n)),
    ('O(n)', lambda n: n),
    ('O(n log n)', lambda n: n * sympy.log(n)),
    ('O(n^2)', lambda n: n ** 2),
    ('O(n^3)', lambda n: n ** 3),
    ('O(2^n)', lambda n: 2 ** n),
)


def classify_growth(expression):
    """Big-O class of an expression in n, from the limits of its ratio to each growth class as n -> oo."""
    n = sympy.Symbol('n', positive=True)
    expr = sympy.sympify(expression, locals={'n': n, 'log': sympy.log, 'sqrt': sympy.sqrt})
    if sympy.limit(expr, n, sympy.oo) < sympy.oo:
        return 'O(1)'
    for name, reference in BIGO_CLASSES:
        ratio = sympy.limit(expr / reference(n), n, sympy.oo)
        if ratio.is_finite and ratio > 0:
            return name
    raise ValueError(f'no Big-O class matches {expression}')


def build_big_o(rng, lang):
    expr, code, answer = rng.choice(BIGO_FORMS)
    assert classify_growth(code) == answer, 'big-O growth check disagrees'
    steps = [('Keep the fastest-growing term and drop constant factors.' if lang == 'en'
              else 'En hızlı büyüyen terimi tut, sabit çarpanları at.')]
    questions = [t.format(expr=expr, n=expr) for t in BIGO_TEMPLATES[lang]]
    return {'key': ('big_o', expr), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


# --- Sorting and BFS tracing with direct simulation --------------------------------------------------------

TRACE_TEMPLATES = {
    'en': (
        'Trace {algo} on {data}. What is the final {label}?',
        'Apply {algo} to {data} and give the final {label}.',
        '{data} Through {algo}, what is the final {label}?',
        'Run {algo} on {data}. State the final {label}.',
    ),
    'tr': (
        '{algo} algoritmasını {data} üzerinde izle. Son {label} nedir?',
        '{algo} algoritmasını {data} üzerinde uygula ve son {label} ver.',
        '{data} {algo} ile işlendiğinde son {label} ne olur?',
        '{algo} algoritmasını {data} üzerinde çalıştır. Son {label} söyle.',
    ),
}


def simulate_bubble(values):
    items = list(values)
    steps = []
    for end in range(len(items) - 1, 0, -1):
        for i in range(end):
            if items[i] > items[i + 1]:
                items[i], items[i + 1] = items[i + 1], items[i]
                steps.append(tuple(items))
    return items, steps


def simulate_bfs(edges, start):
    graph = defaultdict(list)
    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)
    for neighbors in graph.values():
        neighbors.sort()
    seen, order, queue = {start}, [], deque([start])
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return order


def build_trace(rng, lang):
    if rng.random() < 0.5:
        values = [rng.randint(1, 20) for _ in range(rng.randint(4, 6))]
        final, steps = simulate_bubble(values)
        answer = ', '.join(map(str, final))
        assert final == sorted(values), 'bubble sort disagrees with sorted order'
        steps_text = [
            ('Bubble sort compares adjacent pairs and swaps when out of order; the largest value moves right each pass.'
             if lang == 'en' else
             'Kabarcık sıralama komşu çiftleri karşılaştırır ve sıralı değilse yer değiştirir; her geçişte en büyük sağa gider.'),
            ('Passes: ' + ' -> '.join(', '.join(map(str, s)) for s in steps[-3:]) + '.' if steps else 'No swaps needed.'),
        ]
        questions = [t.format(algo='bubble sort' if lang == 'en' else 'kabarcık sıralama',
                              data=', '.join(map(str, values)),
                              label='sorted list' if lang == 'en' else 'sıralı liste') for t in TRACE_TEMPLATES[lang]]
        return {'key': ('bubble', tuple(values)), 'questions': questions, 'answer': answer, 'steps': steps_text,
                'reasoning': '\n'.join(steps_text)}
    nodes = rng.randint(4, 6)
    names = [chr(ord('A') + i) for i in range(nodes)]
    edges = set()
    target = nodes + rng.randint(0, 2)
    while len(edges) < target:
        a, b = rng.sample(names, 2)
        edges.add(tuple(sorted((a, b))))
    edges = sorted(edges)
    start = rng.choice(names)
    order = simulate_bfs(edges, start)
    answer = ' -> '.join(order)
    steps_text = [
        ('Start at %s, visit its neighbors in alphabetical order, then continue with a queue.' % start if lang == 'en'
         else '%s düğümünden başla, komşuları alfabetik sırayla ziyaret et, sonra kuyruğa devam et.' % start),
        (f'Breadth-first order: {answer}.' if lang == 'en' else f'Genişlik öncelikli sıra: {answer}.'),
    ]
    edge_text = ', '.join(f'{a}-{b}' for a, b in edges)
    data = (f'this graph with edges {edge_text} and start {start}' if lang == 'en'
            else f'kenarları {edge_text} olan ve başlangıcı {start} olan bu grafik')
    questions = [t.format(algo='breadth-first search' if lang == 'en' else 'genişlik öncelikli arama',
                          data=data, label='visit order' if lang == 'en' else 'ziyaret sırası')
                 for t in TRACE_TEMPLATES[lang]]
    return {'key': ('bfs', tuple(edges), start), 'questions': questions, 'answer': answer, 'steps': steps_text,
            'reasoning': '\n'.join(steps_text)}


# --- Boolean simplification checked by exhaustive assignment comparison -----------------------------------

BOOL_TEMPLATES = {
    'en': (
        'Simplify the Boolean expression {expr}.',
        'Reduce {expr} to a simpler equivalent form.',
        'Write {expr} in its simplest form.',
        'Find a minimal equivalent of {expr}.',
    ),
    'tr': (
        '{expr} mantıksal ifadesini sadeleştir.',
        '{expr} ifadesini daha basit bir eşdeğere indirge.',
        '{expr} ifadesini en sade halinde yaz.',
        '{expr} için en küçük eşdeğeri bul.',
    ),
}

BOOL_EXPRESSIONS = (
    ('(A and B) or (A and not B)', 'A'),
    ('(A or B) and (A or not B)', 'A'),
    ('(A and B) or (not A and B)', 'B'),
    ('not (not A)', 'A'),
    ('(A or B) and not (A and B)', 'A xor B'),
    ('(A and not B) or (not A and B)', 'A xor B'),
    ('A or (A and B)', 'A'),
    ('A and (A or B)', 'A'),
    ('(A or B) and (not A or B)', 'B'),
    ('not (A or B)', 'not A and not B'),
)


def _evaluate(expr, assignment):
    return expr(assignment['A'], assignment['B'])


def build_boolean(rng, lang):
    text, simplified = rng.choice(BOOL_EXPRESSIONS)
    truth = _bool_table(eval_boolean_of(text))
    match = {'A': lambda a, b: a, 'B': lambda a, b: b, 'A xor B': lambda a, b: a != b,
             'not A and not B': lambda a, b: not a and not b}[simplified]
    assert _bool_table(match) == truth, 'boolean simplification disagrees with its expression'
    answer = simplified
    steps = [('Test every assignment of A and B; the simplified form matches all four rows.' if lang == 'en'
              else 'A ve B\'nin her atamasını dene; sade biçim dört satırın hepsiyle eşleşir.')]
    questions = [t.format(expr=text) for t in BOOL_TEMPLATES[lang]]
    return {'key': ('boolean', text), 'questions': questions, 'answer': answer, 'steps': steps,
            'reasoning': '\n'.join(steps)}


def eval_boolean_of(text):
    """A two-variable Boolean function for the small grammar used above."""
    python = (text.replace(' and ', ' __and__ ').replace(' or ', ' __or__ ')
              .replace('not ', ' __not__ ').replace('xor', ' __xor__ '))
    tokens = python.replace('(', ' ( ').replace(')', ' ) ').split()

    def parse(tokens, variables):
        position = [0]

        def primary():
            token = tokens[position[0]]
            position[0] += 1
            if token == '(':
                value = expr()
                assert tokens[position[0]] == ')'
                position[0] += 1
                return value
            if token == '__not__':
                operand = primary()
                return not operand
            return variables[token]

        def conjunction():
            value = primary()
            while position[0] < len(tokens) and tokens[position[0]] == '__and__':
                position[0] += 1
                operand = primary()  # evaluate before combining, so the cursor always advances
                value = value and operand
            return value

        def expr():
            value = conjunction()
            while position[0] < len(tokens) and tokens[position[0]] in ('__or__', '__xor__'):
                operator = tokens[position[0]]
                position[0] += 1
                right = conjunction()
                value = (value or right) if operator == '__or__' else (value != right)
            return value

        return expr()

    return lambda a, b: parse(tokens, {'A': a, 'B': b})


def variable_variant(builder, rng, lang, variables):
    puzzle = builder(rng, lang)
    names = tuple(rng.sample('ABCDEFGHJKLMNPRSTUVWXYZ', 2))
    mapping = dict(zip(variables, names))
    pattern = r'(?<![A-Za-z])[' + ''.join(variables) + r'](?![A-Za-z])'

    def rename(text):
        return re.sub(pattern, lambda match: mapping[match.group()], text)

    puzzle['questions'] = [rename(question) for question in puzzle['questions']]
    puzzle['answer'] = rename(puzzle['answer'])
    puzzle['steps'] = [rename(step) for step in puzzle['steps']]
    puzzle['key'] = (names, puzzle['key'])
    return puzzle


def build_big_o_variant(rng, lang):
    coefficient, degree, constant = rng.randint(1, 20), rng.randint(1, 3), rng.randint(1, 30)
    kind = rng.choice(('polynomial', 'nlog', 'exponential'))
    if kind == 'polynomial':
        expression = f'{coefficient}n^{degree} + {constant}'
        code = f'{coefficient}*n**{degree} + {constant}'
        answer = 'O(n)' if degree == 1 else f'O(n^{degree})'
    elif kind == 'nlog':
        expression = f'{coefficient}n log n + {constant}'
        code = f'{coefficient}*n*log(n) + {constant}'
        answer = 'O(n log n)'
    else:
        expression = f'{coefficient}2^n + {constant}n'
        code = f'{coefficient}*2**n + {constant}*n'
        answer = 'O(2^n)'
    assert classify_growth(code) == answer, 'big-O growth check disagrees'
    steps = [f'The dominant growth in {expression} is {answer[2:-1]}.' if lang == 'en'
             else f'{expression} ifadesinde baskın büyüme {answer[2:-1]} terimidir.']
    return {'key': (kind, coefficient, degree if kind == 'polynomial' else None, constant),
            'questions': [template.format(expr=expression, n=expression) for template in BIGO_TEMPLATES[lang]],
            'answer': answer, 'steps': steps}


BUILDERS = dict(
    knights_knaves=build_knights_knaves,
    ordering=build_ordering,
    syllogism=build_syllogism,
    proposition=build_proposition,
    equations=build_equations,
    calculus=build_calculus,
    number_theory=build_number_theory,
    counting=build_counting,
    sequence=build_sequence,
    base=build_base,
    big_o=build_big_o,
    trace=build_trace,
    boolean=build_boolean,
)


def instance_key(family, puzzle):
    key = puzzle['key']
    if family == 'knights_knaves':
        people, statements = key
        key = (tuple(sorted(people)), tuple(sorted(set(statements), key=repr)))
    elif family == 'ordering':
        people, clues = key
        names = dict(zip(ORDER_NAMES['tr'], ORDER_NAMES['en']))
        canonical = []
        for clue in clues:
            clue = tuple(names.get(x, x) for x in clue)
            if clue[0] == 'next':
                clue = (clue[0], *sorted(clue[1:]))
            canonical.append(clue)
        key = (tuple(sorted(names.get(p, p) for p in people)), tuple(sorted(set(canonical), key=repr)))
    elif family == 'syllogism':
        premises, conclusion = key
        key = (tuple(sorted(premises)), conclusion)
    elif family == 'sequence':
        kind, terms = key
        key = ({'aritmetik': 'arithmetic', 'geometrik': 'geometric'}.get(kind, kind), terms)
    elif family == 'proposition':
        names, _ = key
        values = tuple(part.strip().endswith(('True', 'Doğru')) for part in puzzle['answer'].split(';'))
        key = (names, values)
    return family, key


def puzzles(count, seed, families=FAMILIES, langs=LANGS):
    """Yield (family, lang, puzzle) rows; each puzzle carries four phrasings and one verified answer."""
    if count < 0:
        raise ValueError('count must be nonnegative')
    if not families or set(families) - set(FAMILIES):
        raise ValueError(f'families must be drawn from {FAMILIES}')
    if not langs or set(langs) - set(LANGS):
        raise ValueError(f'languages must be drawn from {LANGS}')
    rng = random.Random(seed)
    plan = dict(zip(families, split(count, len(families))))
    counts = defaultdict(int)
    seen = set()
    seen_questions = set()
    exhausted = set()
    for _ in range(count):
        while True:
            available = [family for family in families if family not in exhausted]
            if not available:
                raise ValueError('Not enough distinct puzzle instances for requested count')
            family = min(available, key=lambda item: counts[item] - plan[item])
            for attempt in range(100):
                lang = langs[(counts[family] + attempt) % len(langs)]
                if family == 'big_o':
                    puzzle = build_big_o_variant(rng, lang)
                elif family == 'proposition':
                    puzzle = variable_variant(BUILDERS[family], rng, lang, ('P', 'Q'))
                elif family == 'boolean':
                    puzzle = variable_variant(BUILDERS[family], rng, lang, ('A', 'B'))
                else:
                    puzzle = BUILDERS[family](rng, lang)
                key = instance_key(family, puzzle)
                question = rng.choice(puzzle['questions'])
                text_key = ' '.join(unicodedata.normalize('NFKC', question).casefold().split())
                if key not in seen and text_key not in seen_questions:
                    seen.add(key)
                    seen_questions.add(text_key)
                    puzzle['question'] = question
                    counts[family] += 1
                    yield family, lang, puzzle
                    break
            else:
                exhausted.add(family)
                continue
            break


def rows(count, seed, families=FAMILIES, langs=LANGS):
    """Yield one randomly phrased JSON row per puzzle."""
    rng = random.Random(seed)
    for family, lang, puzzle in puzzles(count, seed, families, langs):
        yield emit(family, lang, puzzle['question'], puzzle['steps'], puzzle['answer'], direct=rng.random() < 0.25)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--count', type=int, default=1300, help='number of output rows')
    p.add_argument('--seed', type=int, default=5)
    p.add_argument('--out', default='-', help='JSONL file, or - for standard output')
    p.add_argument('--lang', default='en,tr', help='comma-separated languages, any of en,tr')
    p.add_argument('--family', default=','.join(FAMILIES), help='comma-separated families')
    a = p.parse_args()
    langs = tuple(x.strip() for x in a.lang.split(',') if x.strip())
    families = tuple(x.strip() for x in a.family.split(',') if x.strip())
    stream = sys.stdout if a.out == '-' else open(a.out, 'w', encoding='utf8')
    try:
        written = 0
        counts = defaultdict(int)
        for row in rows(a.count, a.seed, families, langs):
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            written += 1
            counts[row['source']] += 1
    finally:
        if stream is not sys.stdout:
            stream.close()
    print(f'wrote {written} lines to {a.out}', file=sys.stderr)
    print('family counts: ' + ', '.join(f'{family}={counts[family]}' for family in families), file=sys.stderr)


if __name__ == '__main__':
    main()
