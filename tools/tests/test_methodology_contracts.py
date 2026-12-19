"""Structural checks only; semantic scenarios need actual answer review."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]


class MethodContractTests(unittest.TestCase):
    def test_web_prompt_routes_to_owner(self):
        text = (ROOT / 'prompts/project_instructions/research_progress_project_prompt.md').read_text(encoding='utf-8')
        self.assertIn('research-reasoning-auditor', text)

    def test_no_competing_root_skill(self):
        self.assertFalse((ROOT / '.agents/skills/research-exploration').exists())

    def test_core_research_skills_reachable_from_session_instructions(self):
        instructions = (ROOT / 'AGENTS.md').read_text(encoding='utf-8')
        self.assertIn('](docs/skills.md)', instructions)
        routes = re.findall(r'\[([\w-]+)\]\((\.agents/skills/[\w-]+/SKILL\.md)\)', instructions)
        for name, path in routes:
            self.assertEqual(name, Path(path).parent.name)
            self.assertTrue((ROOT / path).is_file(), path)
        required = {
            'research-progress-core', 'research-document-explainer',
            'research-reasoning-auditor', 'modeling-and-literature',
            'research-writing', 'research-communication', 'visual-research-explanation',
        }
        self.assertLessEqual(required, {name for name, _ in routes})

    def test_scenario_ids(self):
        text = (ROOT / 'docs/methodology/research_exploration_regression_cases.md').read_text(encoding='utf-8')
        ids = re.findall(r'^\| (R\d+) \|', text, re.M)
        self.assertGreaterEqual(len(ids), 38)  # Preserve the existing R01–R38 cases.
        self.assertEqual(ids, [f'R{i:02d}' for i in range(1, len(ids) + 1)])
        mapping = (ROOT / 'docs/methodology/research_exploration_mapping.md').read_text(encoding='utf-8')
        for case in set(re.findall(r'R\d{2}', mapping)):
            self.assertIn(case, ids)

    def test_skill_frontmatter(self):
        folders = sorted(folder for folder in (ROOT / '.agents/skills').iterdir() if folder.is_dir())
        self.assertTrue(folders)
        index = (ROOT / 'docs/skills.md').read_text(encoding='utf-8')
        indexed_names = set(re.findall(r'\]\(\.\./\.agents/skills/([a-z0-9-]+)/SKILL\.md\)', index))
        self.assertEqual(indexed_names, {folder.name for folder in folders})
        for folder in folders:
            self.assertTrue(folder.is_dir(), str(folder))
            text = (folder / 'SKILL.md').read_text(encoding='utf-8')
            match = re.match(r'---\nname: ([a-z0-9-]+)\ndescription: (.+)\n---\n', text)
            self.assertIsNotNone(match, str(folder))
            self.assertEqual(match[1], folder.name)
            self.assertLessEqual(len(match[2]), 1024)


if __name__ == '__main__':
    unittest.main()
