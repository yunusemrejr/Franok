"""Offline checks for Franok 2 logic and teacher data."""

import importlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import sympy


class ModuleTests(unittest.TestCase):
    def test_modules_import_without_gpu_runtime(self):
        for name in ('training.v2.logic', 'training.v2.teacher'):
            with self.subTest(name=name):
                self.assertIsNotNone(importlib.import_module(name))
        subprocess.run([sys.executable, '-c',
                        "import sys; import training.v2.teacher; assert 'vllm' not in sys.modules"],
                       check=True, timeout=30)

    def test_seed_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = [Path(directory) / 'first.jsonl', Path(directory) / 'second.jsonl']
            for output in outputs:
                subprocess.run([sys.executable, '-m', 'training.v2.logic', '--count', '30',
                                '--seed', '123', '--out', str(output), '--lang', 'en'],
                               check=True, timeout=100)
            self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())

    def test_two_thousand_distinct_instances(self):
        from training.v2 import logic
        puzzles = list(logic.puzzles(2000, 1))
        self.assertEqual(len(puzzles), 2000)
        keys = [logic.instance_key(family, puzzle) for family, _, puzzle in puzzles]
        self.assertEqual(len(set(keys)), 2000)
        questions = [' '.join(puzzle['question'].casefold().split()) for _, _, puzzle in puzzles]
        self.assertEqual(len(set(questions)), 2000)
        rng = random.Random(1)
        rows = [logic.emit(family, lang, puzzle['question'], puzzle['steps'], puzzle['answer'],
                           direct=rng.random() < 0.25) for family, lang, puzzle in puzzles]
        direct = [row for row in rows if row['reasoning'] == 'direct']
        self.assertTrue(400 <= len(direct) <= 600)
        for row in direct:
            lines = row['turns'][0]['assistant'].splitlines()
            self.assertEqual(len(lines), 2)
            self.assertFalse(lines[0][:1].isdigit())

    def test_canonical_instance_keys(self):
        from training.v2 import logic
        a = {'key': (('A', 'B'), (('A', 'is_knight', 'B'), ('B', 'is_knave', 'A')))}
        b = {'key': (('B', 'A'), (('B', 'is_knave', 'A'), ('A', 'is_knight', 'B'),
                                   ('A', 'is_knight', 'B')))}
        self.assertEqual(logic.instance_key('knights_knaves', a), logic.instance_key('knights_knaves', b))
        a = {'key': (('Ada', 'Ben'), (('next', 'Ada', 'Ben'),))}
        b = {'key': (('Bora', 'Ali'), (('next', 'Bora', 'Ali'),))}
        self.assertEqual(logic.instance_key('ordering', a), logic.instance_key('ordering', b))

    def test_invalid_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'invalid.jsonl'
            result = subprocess.run([sys.executable, '-m', 'training.v2.logic', '--count', '-1',
                                     '--seed', '1', '--out', str(output), '--lang', 'en'],
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('No module named', result.stderr)

    def test_jsonl_cli_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'logic.jsonl'
            subprocess.run([sys.executable, '-m', 'training.v2.logic', '--count', '100',
                            '--seed', '1', '--out', str(output), '--lang', 'en,tr'],
                           check=True, timeout=100)
            rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 100)
        for row in rows:
            self.assertEqual(set(row), {'source', 'lang', 'turns', 'reasoning', 'answer'})
            self.assertEqual(set(row['turns'][0]), {'user', 'assistant'})
            self.assertIsInstance(row['source'], str)
            self.assertIn(row['lang'], ('en', 'tr'))
            self.assertIn(row.get('reasoning'), ('direct', 'stepwise'))
            self.assertIsInstance(row['answer'], str)
            self.assertTrue(row['answer'].strip())
            if 'level' in row:
                self.assertIn(row['level'], ('simple', 'standard', 'technical'))
            self.assertEqual(len(row['turns']), 1)
            turn = row['turns'][0]
            self.assertTrue(turn['user'].strip())
            self.assertTrue(turn['assistant'].strip())
            prefix = 'Answer: ' if row['lang'] == 'en' else 'Cevap: '
            self.assertEqual(turn['assistant'].splitlines()[-1], prefix + row['answer'])
        self.assertEqual({row['lang'] for row in rows}, {'en', 'tr'})
        self.assertEqual({row['reasoning'] for row in rows}, {'direct', 'stepwise'})


class SolverTests(unittest.TestCase):
    def test_unique_knights_and_ordering(self):
        from training.v2 import logic
        rng = random.Random(47)
        for lang in ('en', 'tr'):
            for _ in range(50):
                puzzle = logic.build_knights_knaves(rng, lang)
                people, statements = puzzle['key']
                solutions = logic.solve_knights_knaves(people, statements)
                self.assertEqual(len(solutions), 1)
                self.assertEqual(puzzle['answer'], logic.classify(lang, sorted(solutions[0].items())))
                puzzle = logic.build_ordering(rng, lang)
                people, clues = puzzle['key']
                solutions = logic.solve_ordering(people, clues)
                self.assertEqual(len(solutions), 1)
                self.assertEqual(puzzle['answer'], ', '.join(solutions[0]))

    def test_syllogisms(self):
        from training.v2 import logic
        rng = random.Random(48)
        for lang in ('en', 'tr'):
            for _ in range(50):
                puzzle = logic.build_syllogism(rng, lang)
                premises, conclusion = puzzle['key']
                satisfiable, valid = logic.solve_syllogism(premises, conclusion)
                self.assertTrue(satisfiable)
                expected = ('Yes' if valid else 'No') if lang == 'en' else ('Evet' if valid else 'Hayır')
                self.assertEqual(puzzle['answer'], expected)

    def test_growth_classes_are_symbolic(self):
        from training.v2 import logic
        cases = {
            '3*n*log(n) + 500*n': 'O(n log n)',
            '1000*n + n**2/50': 'O(n^2)',
            '50*log(n) + 7': 'O(log n)',
            'n**2 + 2**n': 'O(2^n)',
            'sqrt(n) + log(n)': 'O(sqrt(n))',
            'n**3 + 1000*n**2': 'O(n^3)',
            '7': 'O(1)',
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(logic.classify_growth(expression), expected)

    def test_counting_space_is_wide(self):
        from training.v2 import logic
        rng = random.Random(49)
        keys = set()
        for _ in range(4000):
            puzzle = logic.build_counting(rng, 'en')
            keys.add(puzzle['key'])
        self.assertGreaterEqual(len(keys), 150)

    def test_turkish_propositions_have_no_english_words(self):
        from training.v2 import logic
        english = ('the', 'if', 'then', 'is', 'and', 'not')
        rng = random.Random(50)
        for _ in range(200):
            puzzle = logic.build_proposition(rng, 'tr')
            text = ' '.join([puzzle['answer'], puzzle['reasoning'], *puzzle['questions']])
            for word in english:
                with self.subTest(word=word, text=text):
                    self.assertNotRegex(text, rf'\b{word}\b')


FAMILIES_UNDER_TEST = ('ordering', 'syllogism', 'proposition', 'equations', 'calculus')
ENGLISH_WORDS = ('the', 'if', 'then', 'answer')


_EQUATION_RE = re.compile(
    r'(?P<lhs>(?:[-+]?\d*(?:/\d+)?[xy](?:\s*[-+]\s*\d*(?:/\d+)?[xy])?'
    r'|[-+]?(?:\d+(?:/\d+)?)?[xy]))\s*=\s*(?P<rhs>[-+]?\d+(?:/\d+)?)(?![0-9/])'
)
_BARE_SOLUTION_RE = re.compile(r'(?<![A-Za-z])(?P<var>[xy])\s*=\s*(?P<value>[-+]?\d+(?:/\d+)?)(?![0-9/])')


def _coefficient(text):
    text = text.replace(' ', '')
    if text in ('', '+'):
        return Fraction(1)
    if text == '-':
        return Fraction(-1)
    return Fraction(text)


def _linear_form(text):
    """Coefficients (coef_x, coef_y, const) of a linear form such as '-3x + 5y' or '12'."""
    text = text.replace(' ', '').replace('−', '-')
    total, sign, term = [0, 0, 0], 1, ''
    for char in text + '+':
        if char in '+-':
            if term:
                if term.endswith('x'):
                    total[0] += sign * _coefficient(term[:-1])
                elif term.endswith('y'):
                    total[1] += sign * _coefficient(term[:-1])
                else:
                    total[2] += sign * _coefficient(term)
            sign = 1 if char == '+' else -1
            term = ''
        else:
            term += char
    return tuple(total)


def _parse_solution(answer):
    values = {}
    for match in _BARE_SOLUTION_RE.finditer(answer):
        values[match.group('var')] = Fraction(match.group('value'))
    assert set(values) == {'x', 'y'}, answer
    return values


def _step_equations(line):
    """Every equation written in one solution line, parsed from the forms ax + by = c, ax = c, by = c, x = v."""
    equations = []
    for match in _EQUATION_RE.finditer(line):
        coef_x, coef_y, const = _linear_form(match.group('lhs'))
        equations.append(((coef_x, coef_y), Fraction(match.group('rhs')) - const))
    return equations


def _holds_at(equation, solution):
    (coef_x, coef_y), right = equation
    return coef_x * solution['x'] + coef_y * solution['y'] == right


def _clue_support_mirror(clue, people):
    from itertools import permutations
    from training.v2 import logic
    return frozenset(order for order in permutations(people)
                     if logic._clue_holds(clue, {person: i for i, person in enumerate(order)}))


class StepwiseTests(unittest.TestCase):
    def test_stepwise_rows_have_solution_lines_and_matching_answer(self):
        from training.v2 import logic
        rng = random.Random(71)
        for family in FAMILIES_UNDER_TEST:
            for lang in ('en', 'tr'):
                for _ in range(50):
                    puzzle = logic.BUILDERS[family](rng, lang)
                    row = logic.emit(family, lang, rng.choice(puzzle['questions']),
                                     puzzle['steps'], puzzle['answer'])
                    with self.subTest(family=family, lang=lang):
                        self.assertEqual(row['reasoning'], 'stepwise')
                        lines = row['turns'][0]['assistant'].splitlines()
                        prefix = 'Answer: ' if lang == 'en' else 'Cevap: '
                        self.assertEqual(lines[-1], prefix + row['answer'])
                        self.assertGreaterEqual(len(lines) - 1, 2)
                        self.assertTrue(all(line.strip() for line in lines[:-1]))

    def test_equation_answers_satisfy_their_equations(self):
        from training.v2 import logic
        rng = random.Random(72)
        x, y = sympy.symbols('x y')
        for lang in ('en', 'tr'):
            for _ in range(50):
                puzzle = logic.build_equations(rng, lang)
                question = rng.choice(puzzle['questions'])
                key = puzzle['key']
                with self.subTest(lang=lang, question=question):
                    if key[0] == 'linear':
                        _, a, b, expected = key
                        value = Fraction(puzzle['answer'])
                        equation = sympy.Eq(a * x + b, a * expected + b)
                        self.assertTrue(sympy.simplify(equation.lhs.subs(x, value) - equation.rhs) == 0)
                    else:
                        _, a, b, c, d, e, f = key
                        values = dict(zip((x, y), (Fraction(part.split('=')[1].strip())
                                                   for part in puzzle['answer'].split(','))))
                        for equation in (sympy.Eq(a * x + b * y, c), sympy.Eq(d * x + e * y, f)):
                            self.assertTrue(sympy.simplify(equation.lhs.subs(values) - equation.rhs) == 0)

    def test_calculus_answers_match_numerical_derivatives_and_simpson(self):
        from training.v2 import logic
        rng = random.Random(73)
        for lang in ('en', 'tr'):
            for _ in range(50):
                puzzle = logic.build_calculus(rng, lang)
                kind, expr, exact = puzzle['key']
                with self.subTest(lang=lang, kind=kind, expr=expr):
                    if kind == 'derivative':
                        function = sympy.lambdify(sympy.Symbol('x'), expr, 'math')
                        derivative = sympy.sympify(puzzle['answer'].replace('^', '**'),
                                                   locals={'x': sympy.Symbol('x')})
                        candidate = sympy.lambdify(sympy.Symbol('x'), derivative, 'math')
                        for _ in range(3):
                            point = rng.uniform(-2.0, 2.0)
                            step = 1e-6
                            slope = (function(point + step) - function(point - step)) / (2 * step)
                            self.assertTrue(math.isclose(slope, candidate(point), rel_tol=1e-4),
                                            f'{expr} at {point}: {slope} vs {candidate(point)}')
                    elif kind == 'integral':
                        self.assertTrue(logic.simpson_check(expr, exact, 1, 2))
                        self.assertEqual(puzzle['answer'], logic.expr_text(exact) + ' + C')
                    else:
                        self.assertEqual(exact, 1)

    def test_calculus_helpers_accept_correct_and_reject_wrong_answers(self):
        from training.v2 import logic
        x = sympy.Symbol('x')
        rng = random.Random(74)
        expr = 3 * x ** 4 + 2 * x
        derivative = sympy.diff(expr, x)
        self.assertTrue(logic.finite_difference_ok(expr, logic.expr_text(derivative), rng))
        self.assertFalse(logic.finite_difference_ok(expr, logic.expr_text(expr), rng))
        integral = sympy.integrate(4 * x ** 3, x)
        self.assertTrue(logic.simpson_check(4 * x ** 3, integral, 1, 2))
        self.assertFalse(logic.simpson_check(4 * x ** 3, 2 * x ** 3, 1, 2))

    def test_turkish_stepwise_rows_have_no_whole_word_english(self):
        from training.v2 import logic
        rng = random.Random(75)
        for family in FAMILIES_UNDER_TEST:
            for _ in range(50):
                puzzle = logic.BUILDERS[family](rng, 'tr')
                row = logic.emit(family, 'tr', rng.choice(puzzle['questions']),
                                 puzzle['steps'], puzzle['answer'])
                text = row['turns'][0]['user'] + '\n' + row['turns'][0]['assistant']
                for word in ENGLISH_WORDS:
                    with self.subTest(family=family, word=word):
                        self.assertIsNone(re.search(rf'\b{word}\b', text, re.IGNORECASE), text)

    def test_system_generation_has_no_zero_coefficients(self):
        from training.v2 import logic
        rng = random.Random(76)
        for lang in ('en', 'tr'):
            for _ in range(100):
                while True:
                    puzzle = logic.build_equations(rng, lang)
                    if puzzle['key'][0] == 'system':
                        break
                _, a, b, c, d, e, f = puzzle['key']
                with self.subTest(lang=lang, key=puzzle['key']):
                    self.assertNotIn(0, (a, b, d, e))

    def test_every_system_step_equation_holds_at_the_solution(self):
        from training.v2 import logic
        rng = random.Random(77)
        for lang in ('en', 'tr'):
            for _ in range(100):
                while True:
                    puzzle = logic.build_equations(rng, lang)
                    if puzzle['key'][0] == 'system':
                        break
                _, a, b, c, d, e, f = puzzle['key']
                solution = _parse_solution(puzzle['answer'])
                with self.subTest(lang=lang, key=puzzle['key'], steps=puzzle['steps']):
                    equations = [equation for line in puzzle['steps']
                                 for equation in _step_equations(line)]
                    self.assertGreaterEqual(len(equations), 4, puzzle['steps'])
                    for equation in equations:
                        self.assertTrue(_holds_at(equation, solution),
                                        f'{equation!r} fails at {solution}: {puzzle["steps"]}')

    def test_no_ordering_step_rules_out_nothing(self):
        from training.v2 import logic
        rng = random.Random(78)
        for lang in ('en', 'tr'):
            for _ in range(100):
                puzzle = logic.build_ordering(rng, lang)
                with self.subTest(lang=lang, key=puzzle['key']):
                    for line in puzzle['steps']:
                        self.assertNotRegex(line, r'\brules out 0\b')
                        self.assertNotRegex(line, r'\b0 tanesini eler\b')
                    idle = [line for line in puzzle['steps'] if 'nothing new' in line
                            or 'yeni bir şey eklemez' in line]
                    self.assertLessEqual(len(idle), 1, puzzle['steps'])

    def test_ordering_clues_are_not_equivalent(self):
        from training.v2 import logic
        rng = random.Random(79)
        for lang in ('en', 'tr'):
            for _ in range(100):
                puzzle = logic.build_ordering(rng, lang)
                people, clues = puzzle['key']
                supports = [_clue_support_mirror(clue, people) for clue in clues]
                with self.subTest(lang=lang, key=puzzle['key']):
                    self.assertEqual(len(supports), len(set(supports)), puzzle['key'])
                    self.assertEqual(len(set(clues)), len(clues), puzzle['key'])


class TeacherTests(unittest.TestCase):
    def test_curated_seed_coverage(self):
        from training.v2 import teacher
        self.assertGreaterEqual(len(teacher.CONCEPTS), 500)
        self.assertGreaterEqual(len(teacher.CONFUSED), 250)

    def test_answers_are_not_substrings_or_numbers_in_wrong_answers(self):
        from training.v2 import teacher
        self.assertTrue(teacher.answer_kept('Paris', 'The answer is Paris.'))
        self.assertFalse(teacher.answer_kept('Paris', 'The answer is Parisian.'))
        self.assertFalse(teacher.answer_kept('1', 'The answer is 10.'))
        self.assertFalse(teacher.answer_kept('x = 1, y = 2', 'x = 2, y = 1'))

    def test_puzzle_input_is_logic_jsonl(self):
        from training.v2 import teacher
        row = {'source': 'logic', 'lang': 'en', 'turns': [{'user': 'What is 1 + 1?',
               'assistant': 'Add the two numbers.\nAnswer: 2'}], 'answer': '2'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'puzzle.jsonl'
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            items = teacher.load_items(path, 'explain-puzzles')
            self.assertEqual(items['en'], [('What is 1 + 1?\n\nAdd the two numbers.\nAnswer: 2', '2')])
            seed = next(teacher.puzzle_seeds(items, ('en',)))
            self.assertIn('Add the two numbers.', seed['prompt'])
            self.assertEqual(teacher.puzzle_problem(seed, '1. Add 1 and 1.\n2. This makes 2.\nAnswer: 3'), 'answer_changed')
            self.assertIsNone(teacher.puzzle_problem(seed, '1. Add 1 and 1.\n2. This makes 2.\nAnswer: 2'))

    def test_filter_language_length_and_thinking(self):
        from training.v2 import teacher
        seed = {'task': 'levels', 'lang': 'en', 'level': 'simple'}
        short = 'A plant uses sunlight and water to make food for itself.'
        self.assertIsNone(teacher.reply_problem('levels', seed, short))
        self.assertEqual(teacher.reply_problem('levels', seed, '<think>hidden</think> ' + short), 'thinking_tag')
        self.assertEqual(teacher.reply_problem('levels', seed, 'word ' * 121), 'too_long')
        self.assertEqual(teacher.reply_problem('levels', seed,
            'Bu bitki güneş ışığını ve suyu kullanarak kendi besinini üretir.'), 'wrong_language')


if __name__ == '__main__':
    unittest.main()
