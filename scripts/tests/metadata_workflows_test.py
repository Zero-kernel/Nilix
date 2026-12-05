"""Execute the actual inline PR resolver against representative API responses."""
import json
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]


def scripts(name):
    text = (ROOT / '.github/workflows' / name).read_text()
    return [re.sub(r'^            ', '', block, flags=re.M)
            for block in re.findall(r'          script: \|\n((?:            .*\n|\n)+)', text)]


class MetadataWorkflowTest(unittest.TestCase):
    def resolve(self, name, candidates, linked=True):
        program = '''
const input = JSON.parse(process.argv[1]);
const outputs = {};
const context = {repo: {owner: 'Zero-kernel', repo: 'Nilix'}, payload: {
  workflow_run: {head_sha: 'current', head_branch: 'feature',
    pull_requests: input.linked ? input.candidates.map(pr => ({number: pr.number})) : []}
}};
const core = {info() {}, setOutput(k, v) {outputs[k] = v;}};
const github = {rest: {pulls: {
  get: async ({pull_number}) => ({data: input.candidates.find(pr => pr.number === pull_number)}),
  list() {}
}}, paginate: async () => input.candidates};
(async () => {
''' + scripts(name)[0] + '''
})().then(() => console.log(JSON.stringify(outputs))).catch(error => {console.error(error); process.exit(1);});
'''
        result = subprocess.run(['node', '-e', program, json.dumps({
            'candidates': candidates, 'linked': linked})],
            check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    def pr(self, **overrides):
        return dict(number=237, state='open', body='Plan item: EXT2-MUT',
                    base={'repo': {'full_name': 'Zero-kernel/Nilix'}},
                    head={'sha': 'current', 'ref': 'feature'}, **overrides)

    def test_current_and_fork_without_association(self):
        for name in ('triage.yml', 'plan-milestones.yml'):
            for linked in (True, False):
                with self.subTest(name=name, linked=linked):
                    result = self.resolve(name, [self.pr()], linked)
                    self.assertEqual(result['number'], 237)
                    self.assertEqual(json.loads(result['pull_request'])['body'],
                                     'Plan item: EXT2-MUT')

    def test_stale_closed_foreign_and_ambiguous_notifications_do_not_select(self):
        for name in ('triage.yml', 'plan-milestones.yml'):
            for field, value in [('state', 'closed'),
                                 ('head', {'sha': 'old', 'ref': 'feature'}),
                                 ('head', {'sha': 'current', 'ref': 'other'}),
                                 ('base', {'repo': {'full_name': 'other/repo'}})]:
                pr = self.pr()
                pr[field] = value
                with self.subTest(name=name, field=field, value=value):
                    self.assertEqual(self.resolve(name, [pr]), {})
            second = self.pr()
            second['number'] = 238
            self.assertEqual(self.resolve(name, [self.pr(), second], False), {})
            self.assertEqual(self.resolve(name, [], False), {})

    def test_all_inline_scripts_compile(self):
        for name in ('triage.yml', 'plan-milestones.yml'):
            for script in scripts(name):
                subprocess.run(['node', '-e',
                                'new (Object.getPrototypeOf(async function(){}).constructor)(process.argv[1]);',
                                script], check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
