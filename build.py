"""Writes index.html. Numbers: Table "main" of arXiv 2612.26425. Run: python3 build.py"""
def clip(name, w, h, title, text, label):
    return f'''<figure class="clip">
<video controls muted loop playsinline preload="none" width="{w}" height="{h}" poster="videos/{name}.jpg" aria-label="{label}"><source src="videos/{name}.mp4" type="video/mp4"></video>
<figcaption><strong>{title}</strong> {text}</figcaption>
</figure>'''
OPEN = ''.join([
 clip('replay-close-laptop',960,392,'Close the laptop.','The real robot closes the lid. Ego-100k follows the same motion but leaves the lid partly open. Ctrl-World gets this one right.','Close the laptop: real trial and five replays'),
 clip('replay-pen-in-cup',960,392,'Put the pen in the cup.','The real trial succeeds. Of the five world models, only Ctrl-World shows the pen ending up in the cup.','Put the pen in the cup: real trial and five replays'),
 clip('replay-fold-towel',960,392,'Fold the towel.','The real trial succeeds, and all five replays are judged failures.','Fold the towel: real trial and five replays'),
 clip('contact-stack-block',960,392,'Stack the green block on the red cylinder, wrist view.','A real failure that every world model also gets right as a verdict. The wrist camera shows how differently they render the objects near contact.','Stack the block: wrist view of the real trial and five replays'),
])
CLOSED = ''.join([
 clip('closed-block-on-plate',960,392,'Agreement on a success.','Pick up the green block and place it in the white plate. The real trial and the Ego-100k rollout both succeed.','Closed loop, block on plate: real above Ego-100k'),
 clip('closed-fold-towel',960,392,'Agreement on a failure.','Fold the towel. The policy fails on the real robot and inside Ego-100k.','Closed loop, fold the towel: real above Ego-100k'),
 clip('closed-move-towel',960,392,'False success.','Move the towel from left to right. The real trial fails, but the rollout in Ctrl-World is judged a success.','Closed loop, move the towel: real above Ctrl-World'),
 clip('closed-close-laptop',960,212,'False failure in both settings.','Close the laptop. Left to right: the real success, the Ego-100k replay and the Ego-100k closed-loop rollout. The lid stays open in both generated videos.','Close the laptop: real, open-loop replay and closed loop'),
])
R = [('Open loop',[('Real video (judge check)','0.97','97.1','5.0','1.8','ref'),('Ctrl-World','0.50','60.9','8.5','54.7',''),('Ego-100k','0.61','53.9','5.0','66.9','main'),('Ego-20k','0.13','47.7','7.8','74.8',''),('Wan-init','0.03','39.4','2.1','90.3',''),('+ real rollouts','0.30','48.2','3.5','76.3','')]),
     ('Closed loop',[('Real trial repeated','–','71.4','–','–','ref'),('Ctrl-World','0.32','49.6','22.7','69.6',''),('Ego-100k','0.44','52.3','14.5','70.9','main'),('Ego-20k','0.35','51.3','9.3','76.1',''),('Wan-init','0.16','47.5','8.1','83.4',''),('+ real rollouts','0.28','47.5','9.9','82.2','')])]
ROWS=''.join(f'<tbody><tr class="group"><th colspan="5" scope="rowgroup">{g}</th></tr>'+''.join(f'<tr class="{c}"><th scope="row">{n}</th><td>{t}</td><td>{a}</td><td>{fs}</td><td>{ff}</td></tr>' for n,t,a,fs,ff,c in rs)+'</tbody>' for g,rs in R)
BIB='''@article{twintrial2026,
  title   = {Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators},
  author  = {Qin Zhao and Haobo Li and Yanhong Zeng and Xinyang Wang and Zeyu Lou and Yujun Shen and Bo Dai},
  journal = {arXiv preprint arXiv:2612.26425},
  year    = {2026}
}'''
HTML=f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TwinTrial: Correlation Is Not Agreement</title>
<meta name="description" content="A world model can rank robot policies correctly and still get almost half of its individual verdicts wrong. Paper, code, weights and data.">
<meta property="og:title" content="Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators">
<meta property="og:description" content="A world model can rank robot policies correctly and still get almost half of its individual verdicts wrong.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://robbyant-research.github.io/TwinTrial/">
<meta property="og:image" content="https://robbyant-research.github.io/TwinTrial/assets/teaser.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="https://robbyant-research.github.io/TwinTrial/">
<link rel="icon" type="image/png" href="assets/favicon.png">
<link rel="apple-touch-icon" href="assets/favicon.png">
<style>
:root{{--ink:#252b32;--muted:#5b6670;--line:#dce0e4;--blue:#0067a3;--teal:#26766b;--rust:#b4532a;--wash:#f5f7f9}}
*{{box-sizing:border-box}}
body{{margin:0;color:var(--ink);background:#fff;font:17px/1.6 "Helvetica Neue",Helvetica,Arial,sans-serif}}
main,header{{max-width:1080px;margin:0 auto;padding:0 24px}}
header{{padding-top:64px;text-align:center}}
h1{{font-size:clamp(28px,4.4vw,44px);line-height:1.18;letter-spacing:-.015em;margin:0 auto 24px;max-width:900px;text-wrap:balance}}
h2{{font-size:28px;line-height:1.25;letter-spacing:-.01em;margin:72px 0 12px;text-wrap:balance}}
p{{max-width:760px;margin:0 0 16px}}
a{{color:var(--blue)}}
.authors{{margin:0 auto 6px;max-width:860px}} .authors span{{white-space:nowrap;margin:0 7px}}
.aff{{color:var(--muted);font-size:15px;margin:0 auto 4px;max-width:900px}}
nav{{display:flex;flex-wrap:wrap;gap:10px;justify-content:center;margin:26px 0 44px}}
nav a{{border:1px solid var(--ink);border-radius:6px;padding:9px 18px;color:var(--ink);text-decoration:none;font-weight:600;font-size:15px}}
nav a:hover{{background:var(--ink);color:#fff}}
a:focus-visible,button:focus-visible,video:focus-visible{{outline:3px solid var(--blue);outline-offset:2px}}
figure{{margin:28px 0}} img{{display:block;width:100%;height:auto}}
figcaption{{color:var(--muted);font-size:15px;line-height:1.5;margin-top:10px;max-width:800px}} figcaption strong{{color:var(--ink)}}
.lead{{font-size:20px;line-height:1.55}}
.clips{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:32px 28px;margin-top:24px}}
.clip{{margin:0}} video{{display:block;width:100%;height:auto;background:#10141b;border-radius:4px}}
.scroll{{overflow-x:auto;margin:24px 0 12px}}
table{{border-collapse:collapse;width:100%;min-width:640px;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 14px;text-align:right;border-bottom:1px solid var(--line);font-weight:400}} th:first-child{{text-align:left}}
thead th{{font-weight:600;font-size:15px;border-bottom:2px solid var(--ink);vertical-align:bottom}}
.group th{{font-weight:700;padding-top:22px}} .ref th,.ref td{{color:var(--muted);font-style:italic}} .main th,.main td{{font-weight:700;background:var(--wash)}}
.note{{color:var(--muted);font-size:15px}}
.bib{{position:relative}} pre{{background:var(--wash);padding:20px;overflow-x:auto;font:14px/1.55 Menlo,Consolas,monospace;border-radius:6px}}
button{{font:600 14px/1 inherit;font-family:inherit;border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:6px;padding:9px 14px;cursor:pointer}}
footer{{max-width:1080px;margin:72px auto 0;padding:24px;border-top:1px solid var(--line);color:var(--muted);font-size:14px}}
@media(max-width:760px){{.clips{{grid-template-columns:minmax(0,1fr)}}header{{padding-top:40px}}h2{{margin-top:56px;font-size:24px}}}}
</style>
</head>
<body>
<header>
<h1>Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators</h1>
<p class="authors"><span>Qin Zhao<sup>1,2,*</sup></span> <span>Haobo Li<sup>3,*</sup></span> <span>Yanhong Zeng<sup>2,†</sup></span> <span>Xinyang Wang<sup>2</sup></span> <span>Zeyu Lou<sup>4</sup></span> <span>Yujun Shen<sup>2</sup></span> <span>Bo Dai<sup>5,†</sup></span></p>
<p class="aff"><sup>1</sup>Zhejiang University, <sup>2</sup>Ant Group, <sup>3</sup>Shanghai Jiao Tong University, <sup>4</sup>Nanjing University, <sup>5</sup>The University of Hong Kong</p>
<p class="aff"><sup>*</sup>Equal contribution, <sup>†</sup>Corresponding authors</p>
<nav aria-label="Resources"><a href="https://arxiv.org/abs/2612.26425">Paper</a><a href="https://github.com/robbyant-research/TwinTrial">Code</a><a href="https://huggingface.co/Robbyant-Research/TwinTrial-WM">Weights</a><a href="https://huggingface.co/datasets/Robbyant-Research/TwinTrial-Franka419">Data</a></nav>
</header>
<main>
<p class="lead">World models are increasingly used to test robot policies without a real robot, on the evidence that imagined and real success rates correlate. We checked the individual verdicts. A world model can rank three policies in exactly the real order and still be wrong about 46% of the trials.</p>
<figure><img src="assets/teaser.png" width="2000" height="582" alt="Left: a real trial succeeds while its Ego-100k replay is judged a failure. Middle: ranking agreement falls at finer levels. Right: share of correct verdicts, false successes and false failures for each evaluator.">
<figcaption>Open-loop replay on our Franka setup. Ego-100k ranks the policies perfectly, yet disagrees with 46.1% of real outcomes. Almost all of these errors are real successes that it renders as failures. On real video, the same judge is wrong 2.9% of the time.</figcaption></figure>

<h2>Same actions, different outcome</h2>
<p>In open-loop replay, a world model receives the first frame of a real trial and the robot motion measured in it, so its video should end the same way. Each clip shows the real trial at the top left and five world models around it, with the judge's verdict above each view.</p>
<div class="clips">{OPEN}</div>

<h2>The policy acts inside the world model</h2>
<p>In closed loop, the policy sees only generated frames and chooses its own actions for 30 seconds. Real footage is in the top row and the generated rollout below it, from three cameras, unless noted. If a real trial ends early, its last frame is held.</p>
<div class="clips">{CLOSED}</div>
<p class="note" style="margin-top:24px">These clips were chosen to show different kinds of outcome. They are not a random sample; the table below covers all 419 trials.</p>

<h2>TwinTrial pairs every rollout with a real trial</h2>
<p>We ran three policies (π0.5, π0 and π0-FAST) on seven tabletop tasks for 419 real trials. Each open-loop and closed-loop rollout starts from the first frames of one of these trials. One judge scores real and generated videos with the same written criteria, so verdicts can be compared trial by trial.</p>
<figure><img loading="lazy" src="assets/protocol.png" width="2000" height="445" alt="Protocol: paired real, open-loop and closed-loop rollouts, a shared judge, reliability metrics and trust signals.">
<figcaption>Paired rollouts share an initial state and a judge. We then measure aggregate agreement, per-trial verdicts and video fidelity, and test whether a single rollout can signal that it should not be trusted.</figcaption></figure>

<h2>Agreement is far lower than ranking suggests</h2>
<div class="scroll" tabindex="0" role="region" aria-label="Results table"><table>
<thead><tr><th scope="col">Evaluator</th><th scope="col">Kendall's τ<br>over 21 cells</th><th scope="col">Verdicts that<br>agree (%)</th><th scope="col">False success<br>rate (%)</th><th scope="col">False failure<br>rate (%)</th></tr></thead>
{ROWS}</table></div>
<p class="note">Franka, 419 trials. A cell is one task and policy pair. False success rate is over real failures, and false failure rate is over real successes. Ego-20k, Wan-init and + real rollouts are controlled variants of Ego-100k.</p>
<p>Pretraining on human video and longer post-training both reduce false failures. The hardest errors to catch are clean, plausible videos in which the success simply never happens.</p>

<h2>Ego-100k, the world model we study</h2>
<p>Ego-100k is pretrained on egocentric human video, then post-trained on robot data for 100,000 steps. Human and robot motion share one action representation, and the model needs no camera calibration.</p>
<figure><img loading="lazy" src="assets/pipeline.png" width="2400" height="1131" alt="Overview: training data and unified action representation, the video model, and closed-loop rollout.">
<figcaption>(a) Training data and the unified action representation. (b) The video model generates 12 frames per view from its memory and the actions. (c) In closed loop, a dynamics model turns the policy's commands into robot states.</figcaption></figure>

<h2>Citation</h2>
<div class="bib"><pre id="bib">{BIB}</pre><button type="button" id="copy">Copy BibTeX</button></div>
</main>
<footer>Code and weights: Apache-2.0. Data: CC BY 4.0. Copyright 2026 Ant Group Co., Ltd.</footer>
<script>
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
if (!still && 'IntersectionObserver' in window) {{
  const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? e.target.play().catch(() => {{}}) : e.target.pause()), {{threshold: .5}});
  document.querySelectorAll('video').forEach(v => io.observe(v));
}}
document.getElementById('copy').onclick = async e => {{
  try {{ await navigator.clipboard.writeText(document.getElementById('bib').textContent); e.target.textContent = 'Copied'; }}
  catch {{ getSelection().selectAllChildren(document.getElementById('bib')); e.target.textContent = 'Selected, press Ctrl/Cmd+C'; }}
}};
</script>
</body></html>'''
open('index.html','w').write(HTML)
