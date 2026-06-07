#!/usr/bin/env python3
"""Generate learning_log.md from pipeline_runs.jsonl.

Usage: python generate_learning_log.py [--days 30]
"""

import json, os, sys
from datetime import datetime, timedelta, timezone
from collections import Counter, defaultdict

def load_runs(jsonl_path, days=30):
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    runs = []
    if not os.path.exists(jsonl_path):
        return runs
    with open(jsonl_path) as f:
        for line in f:
            try:
                r = json.loads(line)
                ts = r.get('timestamp', '')
                if ts:
                    t = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                    if t >= cutoff:
                        runs.append(r)
            except:
                pass
    return runs

def extract_failures(runs):
    """Extract runs that failed or had low confidence."""
    return [r for r in runs if r.get('status') != 'success' or r.get('verify_confidence', 1.0) < 0.7]

def extract_successes(runs):
    """Extract runs that succeeded with high confidence."""
    return [r for r in runs if r.get('status') == 'success' and r.get('verify_confidence', 0) >= 0.9]

def cluster_failures(failures):
    """Group failures by scene + verify issues pattern."""
    groups = defaultdict(list)
    for r in failures:
        scene = r.get('scene', 'unknown')
        issues = r.get('verify_issues', [])
        key = f"{scene}|{';'.join(sorted(issues))}"
        groups[key].append(r)
    return groups

def generate_markdown(runs, failures, successes, output_path):
    md = "# Learning Log (Auto-generated)\n\n"
    md += f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}\n"
    md += f"> Source: pipeline_runs.jsonl ({len(runs)} runs analyzed)\n"
    md += f"> Failures: {len(failures)} | Successes: {len(successes)}\n\n"
    md += "---\n\n"
    
    # Summary stats
    md += "## Summary Stats\n\n"
    if runs:
        scenes = Counter(r['scene'] for r in runs)
        md += "| Scene | Runs | Success Rate |\n|---|---|---|\n"
        for scene, count in scenes.most_common():
            scene_runs = [r for r in runs if r['scene'] == scene]
            success_rate = sum(1 for r in scene_runs if r.get('status') == 'success') / len(scene_runs) * 100 if scene_runs else 0
            md += f"| {scene} | {count} | {success_rate:.0f}% |\n"
    md += "\n"
    
    # Recent failures
    if failures:
        md += "## Recent Failures\n\n"
        groups = cluster_failures(failures)
        for pattern_key, group_runs in groups.items():
            scene = pattern_key.split('|')[0]
            count = len(group_runs)
            latest = max(group_runs, key=lambda r: r.get('timestamp', ''))
            md += f"### {scene} ({count} occurrences)\n\n"
            if latest.get('verify_issues'):
                md += "Issues detected:\n"
                for issue in latest['verify_issues']:
                    md += f"- {issue}\n"
            if latest.get('verify_warnings'):
                md += "Warnings:\n"
                for warn in latest['verify_warnings']:
                    md += f"- {warn}\n"
            md += f"\nLatest: {latest.get('timestamp', 'unknown')}\n\n"
    
    # Recent successes
    if successes:
        md += "## Recent Successes\n\n"
        for s in successes[-5:]:
            md += f"- **{s['scene']}** — {s.get('file_hash','')[:8]} — conf={s.get('verify_confidence',0):.3f}\n"
    
    md += "\n---\n*Auto-generated. Do not edit manually.*\n"
    return md

def main():
    days = 30
    if '--days' in sys.argv:
        idx = sys.argv.index('--days')
        days = int(sys.argv[idx+1])
    
    jsonl_path = '/tmp/hermes_extract/pipeline_runs.jsonl'
    output_path = os.path.expanduser('~/.hermes/brain/vision_intelligence/learning_log.md')
    
    runs = load_runs(jsonl_path, days)
    failures = extract_failures(runs)
    successes = extract_successes(runs)
    
    md = generate_markdown(runs, failures, successes, output_path)
    
    with open(output_path, 'w') as f:
        f.write(md)
    
    print(f'✅ Generated learning_log.md: {len(runs)} runs, {len(failures)} failures, {len(successes)} successes')

if __name__ == '__main__':
    main()