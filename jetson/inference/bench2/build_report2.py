"""Build the overnight report (HTML) from results/ (+ figures).

  python make_figures2.py && python build_report2.py results report/overnight_test.html

Reads results/{A,B,C,D,E,F}, the frame sets' scenes.json, results/fig/*.jpg and the narrative
in report2_text/*.html (KEY.html replaces {{KEY}} in report2_template.html;
kpis.json fills the summary tiles). Missing parts are left out of the page, not faked.
The template and the narrative files are not in this repo: add your own report2_template.html
(with {{KEY}} placeholders) and report2_text/ before running it.
"""
import base64
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_KEYS = ('SUMMARY_HEADLINE', 'SUMMARY_TEXT', 'RECOMMENDATIONS', 'A_TEXT', 'B_TEXT', 'C_TEXT',
             'D_TEXT', 'E_TEXT', 'F_TEXT', 'CAVEATS')


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def jload(path):
    return json.load(open(path)) if os.path.exists(path) else None


def part_A(res):
    out = {}
    for name in ('frames', 'sweep'):
        p = os.path.join(HERE, 'data', name, 'scenes.json')
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        fr = d['frames']
        vis = [sum(1 for t in f['truth'] if t['kind'] == 'house' and t['px'] >= 500) for f in fr]
        hidden = [t['hidden'] for f in fr for t in f['truth'] if t['kind'] == 'house' and t['px'] >= 500]
        out[name] = {'frames': len(fr), 'scenes': len(d['scenes']),
                     'by_seq': {s: sum(f['seq'] == s for f in fr) for s in ('approach', 'look', 'patrol')},
                     'houses_per_frame': np.bincount(vis, minlength=5).tolist(),
                     'house_views': len(hidden),
                     'hidden_share': round(float(np.mean([h > 0.01 for h in hidden])), 3) if hidden else 0}
    out['color_stats'] = jload(os.path.join(res, 'A', 'color_stats.json'))
    return out


def part_C(res):
    t = jload(os.path.join(res, 'C', 'tune.json'))
    if not t:
        return None
    out = {'configs': t['configs'], 'trace': t['trace'], 'results': {}}
    for name, r in t['results'].items():
        a = r['all']
        out['results'][name] = {k: a[k] for k in a if k not in ('false_examples',)}
        out['results'][name]['holdout'] = r['holdout']
        out['results'][name]['sweep'] = r.get('sweep')
    out['hue_hist'] = {k: v['h'] for k, v in t['hue_hist'].items()}
    out['sv_hist'] = {k: {'s': v['s'], 'v': v['v']} for k, v in t['hue_hist'].items()}
    y = os.path.join(res, 'C', 'house_vision_tuned.yaml')
    out['yaml'] = open(y).read() if os.path.exists(y) else ''
    return out


def part_B(res):
    s = jload(os.path.join(res, 'B', 'score.json'))
    if not s:
        return None
    modes = {k: {kk: v[kk] for kk in ('key', 'totals', 'confusion', 'by_dist', 'by_hidden', 'approach',
                                       'false_kinds', 'threshold_scan') if kk in v}
             for k, v in s['modes'].items() if 'totals' in v}
    prog = jload(os.path.join(res, 'B', 'progress.json')) or {}
    return {'modes': modes, 'prompts': s['prompts'], 'timing': s.get('timing'), 'n_frames': s['n_frames'],
            'engine_load_s': prog.get('load_s')}


def part_D(res):
    return jload(os.path.join(res, 'D', 'fusion.json'))


def tegra(path, interval_s=1.0):
    rows = []
    for i, line in enumerate(open(path, errors='replace')):
        m = re.search(r'RAM (\d+)/(\d+)MB', line)
        if not m:
            continue
        r = {'t': i * interval_s, 'ram': int(m.group(1))}
        sw = re.search(r'SWAP (\d+)/', line)
        r['swap'] = int(sw.group(1)) if sw else 0
        g = re.search(r'GR3D_FREQ (\d+)%(?:@\[?(\d+))?', line)
        if g:
            r['gpu'] = int(g.group(1))
            if g.group(2):
                r['gpu_mhz'] = int(g.group(2))
        for name, val in re.findall(r'(\w+)@(-?[\d.]+)C', line):
            r['temp_' + name.lower()] = float(val)
        rows.append(r)
    return rows


def part_E(res):
    d = os.path.join(res, 'E')
    v = jl(os.path.join(d, 'voice.jsonl'))
    if not v:
        return None
    t0 = v[0]['t']
    out = {'voice': [{'t': round((x['t'] - t0) / 60, 2), 'total': round(x['asr_s'] + x['parse_s'], 3),
                      'asr': x['asr_s'], 'parse': x['parse_s'], 'src': x['source'], 'by': x['answered_by'],
                      'chain': x['chain'], 'ok': x['ok'], 'fb': len(x.get('fallback_errors') or []) > 0,
                      'err': (x.get('error') or '')[:120]} for x in v]}
    mem = jl(os.path.join(d, 'mem.jsonl'))
    out['mem'] = [{'t': round((m['t'] - t0) / 60, 2), 'used': m['used'], 'swap': m['swap_used'],
                   'label': m['label'], 'rss': m['rss']} for m in mem]
    tg = os.path.join(d, 'tegrastats.log')
    if os.path.exists(tg):
        rows = tegra(tg)
        step = max(1, len(rows) // 600)
        out['tegra'] = [dict(r, t=round(r['t'] / 60, 2)) for r in rows[::step]]
        out['tegra_minutes_offset'] = round((t0 - (mem[0]['t'] if mem else t0)) / 60, 2)
    loop = jl(os.path.join(d, 'clipseg', 'loop.jsonl'))
    if loop:
        lt0 = loop[0]['t']
        per_min = {}
        for x in loop:
            per_min.setdefault(int((x['t'] - lt0) // 60), []).append(x['ms'])
        out['clipseg'] = [[k + round((lt0 - t0) / 60, 2), float(np.median(v_)), float(np.percentile(v_, 95)), len(v_)]
                          for k, v_ in sorted(per_min.items())]
    for f in ('clipseg_alive', 'whisper_alive'):
        p = os.path.join(d, f)
        out[f] = open(p).read().strip() if os.path.exists(p) else None
    dm = os.path.join(d, 'dmesg.txt')
    out['dmesg'] = open(dm).read()[-2000:] if os.path.exists(dm) else ''
    return out


def part_F(res):
    d = os.path.join(res, 'F')
    out = {'variants': {}, 'models': {}}
    for p in glob.glob(os.path.join(d, 'transcripts_*.json')):
        t = json.load(open(p))
        out['variants'][t['variant']] = {'prompt': t['prompt'], 'clean': t['clean'], 'noisy': t['noisy'],
                                         'examples': [(r['case'], r['set'], r['voice'], r['transcript'])
                                                      for r in t['rows'] if r['key_err'] > 0][:40]}
    bv = os.path.join(d, 'best_variant.txt')
    out['best_variant'] = open(bv).read().strip() if os.path.exists(bv) else None
    cases = [json.loads(l) for l in open(os.path.join(HERE, 'data', 'commands2.jsonl')) if l.strip()]
    for p in glob.glob(os.path.join(d, 'parse_*.json')):
        r = json.load(open(p))
        m = {'text_ok': sum(x['ok'] for x in r['text']), 'text_n': len(r['text']),
             'text_fails': [(x['case'], cases[x['case']]['text'], x['got']['intent'], x.get('error'))
                            for x in r['text'] if not x['ok']],
             'adjustments': r.get('adjustments'), 'response_mode': r.get('response_mode')}
        for s in ('clean', 'noisy'):
            sub = [x for x in r['audio'] if x['set'] == s]
            m[s] = {'ok': sum(x['ok'] for x in sub), 'n': len(sub),
                    'total_median': statistics.median(x['total_s'] for x in sub),
                    'total_p90': float(np.percentile([x['total_s'] for x in sub], 90)),
                    'fails': [(x['case'], x['voice'], x['transcript'], x['got']['intent']) for x in sub if not x['ok']]}
        tags = {}
        for x in r['text'] + r['audio']:
            tg = x.get('tag') or cases[x['case']].get('tag')
            tags.setdefault(tg, [0, 0])
            tags[tg][0] += x['ok']
            tags[tg][1] += 1
        m['by_tag'] = tags
        calls = r.get('calls', [])
        ok = [c for c in calls if c['status'] == 200]
        m['calls'] = len(calls)
        m['latency'] = sorted(c['latency_s'] for c in ok)
        m['tokens_median'] = statistics.median([c['tokens'] for c in ok if c.get('tokens')]) if ok else None
        m['http_errors'] = {}
        for c in calls:
            if c['status'] != 200:
                m['http_errors'][str(c['status'])] = m['http_errors'].get(str(c['status']), 0) + 1
        m['over_3s'] = sum(c['latency_s'] > 3 for c in ok)
        out['models'][r['model']] = m
    out['failover'] = jload(os.path.join(d, 'failover.json'))
    out['n_cases'] = len(cases)
    out['n_audio_cases'] = sum(c.get('audio', True) for c in cases)
    return out


def main():
    res, out_path = sys.argv[1], sys.argv[2]
    data = {'A': part_A(res), 'B': part_B(res), 'C': part_C(res), 'D': part_D(res),
            'E': part_E(res), 'F': part_F(res)}
    kp = os.path.join(HERE, 'report2_text', 'kpis.json')
    data['kpis'] = json.load(open(kp)) if os.path.exists(kp) else []
    figs = jload(os.path.join(res, 'fig', 'figures.json')) or {}
    data['fig'] = figs

    def img(name):
        p = os.path.join(res, 'fig', name)
        if not os.path.exists(p):
            return ''
        return 'data:image/jpeg;base64,' + base64.b64encode(open(p, 'rb').read()).decode()

    html = open(os.path.join(HERE, 'report2_template.html'), encoding='utf-8').read()
    html = html.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')))
    for k in ('dataset', 'approach', 'examples', 'sweep'):
        html = html.replace(f'IMG_{k.upper()}', img(k + '.jpg'))
    for key in TEXT_KEYS:
        f = os.path.join(HERE, 'report2_text', key + '.html')
        html = html.replace('{{' + key + '}}', open(f, encoding='utf-8').read().strip() if os.path.exists(f) else '')
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    open(out_path, 'w', encoding='utf-8').write(html)
    json.dump(data, open(os.path.join(res, 'report_data.json'), 'w'), indent=1)
    print('wrote', out_path, len(html) // 1024, 'KB')


if __name__ == '__main__':
    main()
