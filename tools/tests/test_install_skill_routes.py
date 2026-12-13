"""Verify replacement preservation, link resolution and repeat installation."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install_skill_routes import install


class SkillRouteTests(unittest.TestCase):
    def test_preserve_then_route_and_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, dest, backup = base/'repo/.agents/skills', base/'user/skills', base/'backup'
            skill = source/'example/SKILL.md'
            skill.parent.mkdir(parents=True)
            skill.write_text('---\nname: example\ndescription: Explain examples.\n---\nCanonical\n')
            old = dest/'example'; old.mkdir(parents=True)
            (old/'SKILL.md').write_text('old workflow')
            (old/'private.txt').write_text('preserve bytes')
            other = dest/'unrelated'; other.mkdir()
            (other/'SKILL.md').write_text('unrelated')
            install(source, dest, backup)
            self.assertEqual((old/'SKILL.md').read_text(), 'old workflow')
            self.assertFalse(backup.exists())
            install(source, dest, backup, True)
            self.assertEqual((backup/'example/private.txt').read_text(), 'preserve bytes')
            self.assertIn(skill.resolve().as_posix(), (old/'SKILL.md').read_text())
            self.assertFalse((old/'private.txt').exists())
            self.assertEqual((other/'SKILL.md').read_text(), 'unrelated')
            self.assertEqual(install(source, dest, backup, True), [('example', 'unchanged')])

    def test_refuse_unsafe_backup_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base/'canonical/example'; source.mkdir(parents=True)
            (source/'SKILL.md').write_text('---\nname: example\ndescription: Examples.\n---\n')
            with self.assertRaises(ValueError):
                install(source.parent, base/'user', base/'user/backup', True)
            self.assertFalse((base/'user').exists())

    def test_retire_only_generated_routes_from_this_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, dest, backup = base/'canonical', base/'skills', base/'backup'
            for name in ['report', 'merged', 'customized', 'with-assets', 'other-workflow']:
                owner = source/name
                owner.mkdir(parents=True)
                (owner/'SKILL.md').write_text(f'---\nname: {name}\ndescription: Write.\n---\n')
            install(source, dest, backup, True)
            original = (dest/'merged/SKILL.md').read_bytes()
            (dest/'customized/SKILL.md').write_text('A local workflow with its own instructions.')
            (dest/'with-assets/template.md').write_text('A local template.')
            foreign = base/'other'/'different'
            foreign.mkdir(parents=True)
            (foreign/'SKILL.md').write_text('---\nname: different\ndescription: Other.\n---\n')
            install(foreign.parent, dest, backup, True)
            for name in ['merged', 'customized', 'with-assets', 'other-workflow']:
                shutil.rmtree(source/name)

            retired = ['merged', 'customized', 'with-assets', 'different']
            self.assertIn(('merged', 'retire'), install(source, dest, backup, retire=retired))
            self.assertTrue((dest/'merged').exists())
            self.assertFalse(backup.exists())
            install(source, dest, backup, True, retired)
            self.assertEqual({p.name for p in dest.iterdir()}, {'report', 'customized', 'with-assets', 'different', 'other-workflow'})
            self.assertEqual((backup/'merged/SKILL.md').read_bytes(), original)
            self.assertEqual(install(source, dest, backup, True, retired), [('report', 'unchanged')])


if __name__ == '__main__':
    unittest.main()
