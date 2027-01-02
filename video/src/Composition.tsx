import React from "react";
import {loadFont} from "@remotion/fonts";
import {Audio} from "@remotion/media";
import {
  AbsoluteFill,
  Composition,
  Easing,
  Img,
  Interactive,
  Sequence,
  interpolate,
  interpolateColors,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import data from "./data.json";

const FONT = "Inter Display";
loadFont({family: FONT, url: staticFile("InterDisplay-SemiBold.otf"), weight: "600"});
loadFont({family: FONT, url: staticFile("InterDisplay-Medium.otf"), weight: "500"});

const INK = "#1d1d1f";
const GREY = "#6e6e73";
const BLUE = "#0071e3";
const ORANGE = "#ff9500";
const OUT = Easing.bezier(0.16, 1, 0.3, 1);
const INOUT = Easing.bezier(0.65, 0, 0.35, 1);
const on = (f: number, a: number, b: number, easing = OUT) =>
  interpolate(f, [a, b], [0, 1], {extrapolateLeft: "clamp", extrapolateRight: "clamp", easing});

// A drawn heartbeat: small bump, sharp peak, slow wave.
const bump = (x: number, m: number, s: number) => Math.exp(-(((x - m) / s) ** 2));
const beat = (x: number) =>
  0.1 * bump(x, 0.05, 0.018) - 0.16 * bump(x, 0.102, 0.009) + bump(x, 0.125, 0.0125) - 0.28 * bump(x, 0.15, 0.011) + 0.26 * bump(x, 0.38, 0.055);
const path = (fn: (x: number) => number, w: number, h: number, n = 500) =>
  Array.from({length: n + 1}, (_, i) => `${i ? "L" : "M"}${((i / n) * w).toFixed(1)} ${(h - fn(i / n) * h).toFixed(1)}`).join("");

const Scene: React.FC<{children: React.ReactNode; last?: boolean}> = ({children, last}) => {
  const f = useCurrentFrame();
  const {durationInFrames: d} = useVideoConfig();
  return <AbsoluteFill style={{opacity: last ? 1 : 1 - on(f, d - 10, d - 1, Easing.linear)}}>{children}</AbsoluteFill>;
};

const Headline: React.FC<{children: string; top?: number; size?: number; delay?: number; until?: number}> = ({children, top = 130, size = 100, delay = 0, until = 1e6}) => {
  const f = useCurrentFrame();
  return (
    <Interactive.Div
      name="Headline"
      style={{
        position: "absolute", top, width: "100%", textAlign: "center", fontSize: size, fontWeight: 600, letterSpacing: "-0.025em", lineHeight: 1.1, color: INK,
        opacity: on(f, delay, delay + 18) * (1 - on(f, until - 9, until, Easing.linear)),
        translate: `0px ${30 * (1 - on(f, delay, delay + 26))}px`,
        filter: `blur(${10 * (1 - on(f, delay, delay + 16))}px)`,
      }}
    >
      {children}
    </Interactive.Div>
  );
};

const Note: React.FC<{children: string; at: number; top?: number}> = ({children, at, top = 930}) => {
  const f = useCurrentFrame();
  return (
    <div style={{position: "absolute", top, width: "100%", textAlign: "center", fontSize: 40, fontWeight: 500, color: GREY, opacity: on(f, at, at + 18)}}>{children}</div>
  );
};

const Question = () => {
  const f = useCurrentFrame();
  const p = on(f, 14, 62, INOUT);
  return (
    <Scene>
      <Headline top={330} size={148}>Why change the prior?</Headline>
      <svg viewBox="0 -20 1920 340" style={{position: "absolute", top: 610, width: 1920, height: 340, overflow: "visible"}}>
        <path d={path((x) => beat((x * 1.25 + 0.75) % 1 - 0.1), 1920, 260)} fill="none" stroke={BLUE} strokeWidth={6} strokeLinejoin="round" pathLength={1} strokeDasharray={`${p} 1`} opacity={p > 0 ? 1 : 0} />
      </svg>
    </Scene>
  );
};

// Every cell drawn on its own, then the same grid filled by the GP prior.
const Grid = () => {
  const f = useCurrentFrame();
  const S = 46;
  const rows = [0, 1, 2, 3, 4, 6, 7, 8, 9];
  return (
    <Scene>
      <Headline until={112}>By default, columns are random.</Headline>
      <Headline delay={112}>In a time series, order matters.</Headline>
      <div style={{position: "absolute", top: 430, left: (1920 - 32 * S) / 2}}>
        {data.off.map((row, r) =>
          row.map((v, c) => {
            const a = on(f, 12 + c * 0.9 + r * 1.5, 28 + c * 0.9 + r * 1.5);
            const m = on(f, 128 + c * 1.1, 146 + c * 1.1, INOUT);
            const grey = interpolateColors(v, [-2, 0, 2], ["#ececf0", "#b9b9c0", "#55555b"]);
            const blue = interpolateColors(data.gp[0][rows[r]][c], [-1.9, 0, 1.9], ["#e6f0fc", "#8fbff3", "#0058b8"]);
            return (
              <div key={`${r}-${c}`} style={{position: "absolute", left: c * S, top: r * S, width: S - 6, height: S - 6, borderRadius: 9, opacity: a, scale: String((0.4 + 0.6 * a) * (1 - 0.25 * Math.sin(Math.PI * m))), background: interpolateColors(m, [0, 1], [grey, blue])}} />
            );
          }),
        )}
      </div>
    </Scene>
  );
};

// Real samples of the GP prior. The shift grows continuously, with the same random draws.
const Curves = () => {
  const f = useCurrentFrame();
  const W = 1360, H = 560;
  const k = 12 * on(f, 232, 292, INOUT);
  const lo = Math.min(11, Math.floor(k));
  const draw = on(f, 20, 74, INOUT);
  return (
    <Scene>
      <Headline until={112}>So we generate curves with a GP.</Headline>
      <Headline delay={112} until={212}>But they are all aligned.</Headline>
      <Headline delay={212}>So we shift them in time.</Headline>
      <svg width={W} height={H} style={{position: "absolute", left: 280, top: 370, overflow: "visible"}}>
        {data.gp[0].map((_, i) => {
          const y = data.gp[lo][i].map((v, c) => v + (data.gp[lo + 1][i][c] - v) * (k - lo));
          const P = y.map((v, c) => [(c / 31) * W, H / 2 - (v / 2.3) * (H / 2)]);
          const d = P.slice(1).reduce((acc, q, j) => {
            const [p0, p1, p3] = [P[Math.max(0, j - 1)], P[j], P[Math.min(31, j + 2)]];
            return `${acc}C${p1[0] + (q[0] - p0[0]) / 6} ${p1[1] + (q[1] - p0[1]) / 6} ${q[0] - (p3[0] - p1[0]) / 6} ${q[1] - (p3[1] - p1[1]) / 6} ${q[0]} ${q[1]}`;
          }, `M${P[0][0]} ${P[0][1]}`);
          return <path key={i} d={d} fill="none" stroke={i < 6 ? ORANGE : BLUE} strokeWidth={5} strokeLinecap="round" opacity={draw > 0 ? 0.75 : 0} pathLength={1} strokeDasharray={draw < 1 ? `${draw} 1` : undefined} />;
        })}
      </svg>
    </Scene>
  );
};

const Panel: React.FC<{img: string; left: number; at: number; label: string; score: string; color: string}> = ({img, left, at, label, score, color}) => {
  const f = useCurrentFrame();
  const S = 560;
  const r = on(f, at, at + 34, INOUT);
  return (
    <div style={{position: "absolute", left, top: 320, width: S}}>
      <div style={{position: "relative", width: S, height: S, borderRadius: 44, overflow: "hidden", background: "#fff", opacity: on(f, 6, 24)}}>
        <Img src={staticFile(img)} style={{width: S, height: S, clipPath: `circle(${r * 75}% at 50% 50%)`}} />
        <svg viewBox="-2.2 -2.2 4.4 4.4" style={{position: "absolute", inset: 0}}>
          {data.pts.map(([x, y, l], i) => (
            <circle key={i} cx={x} cy={-y} r={0.058 * on(f, 10 + i * 0.2, 22 + i * 0.2)} fill={l ? BLUE : ORANGE} stroke="#fff" strokeWidth={0.018} />
          ))}
        </svg>
      </div>
      <div style={{display: "flex", justifyContent: "space-between", alignItems: "baseline", marginTop: 20, padding: "0 8px", fontSize: 40, fontWeight: 500, color: GREY, opacity: on(f, at + 14, at + 32)}}>
        <span>{label}</span>
        <span style={{color, fontWeight: 600, fontSize: 56, letterSpacing: "-0.02em"}}>{score}</span>
      </div>
    </div>
  );
};

const Bend = () => (
  <Scene>
    <Headline top={110}>It learns to separate harder shapes.</Headline>
    <Panel img="gp.png" left={340} at={38} label="GP" score="54%" color={GREY} />
    <Panel img="gp_shift.png" left={1020} at={82} label="GP + shift" score="89%" color={BLUE} />
  </Scene>
);

const Bar: React.FC<{top: number; label: string; value: number; color: string; at: number}> = ({top, label, value, color, at}) => {
  const f = useCurrentFrame();
  const p = on(f, at, at + 32, INOUT);
  const main = color === BLUE;
  return (
    <div style={{position: "absolute", left: 250, top, display: "flex", alignItems: "center", gap: 32, opacity: on(f, at - 8, at + 4)}}>
      <div style={{width: 300, fontSize: 46, fontWeight: 500, color: main ? INK : GREY}}>{label}</div>
      <div style={{width: 960 * (value / 100) * p, height: 96, borderRadius: 24, background: color}} />
      <div style={{fontSize: 84, fontWeight: 600, letterSpacing: "-0.03em", color: main ? BLUE : GREY, fontVariantNumeric: "tabular-nums"}}>{(value * p).toFixed(1)}%</div>
    </div>
  );
};

const Result = () => (
  <Scene>
    <Headline>Accuracy on 16 real time series datasets.</Headline>
    <Bar top={400} label="Official prior" value={75.5} color="#aeaeb2" at={16} />
    <Bar top={560} label="GP" value={80.8} color="#84b9f3" at={46} />
    <Bar top={720} label="GP + shift" value={85.4} color={BLUE} at={76} />
  </Scene>
);

const End = () => (
  <Scene last>
    <Headline top={430}>nanoTabPFN, trained on a new prior.</Headline>
    <Note at={20} top={590}>github.com/rav-lad/nanotabfn</Note>
  </Scene>
);

const Sfx: React.FC<{src: string; at: number; volume?: number}> = ({src, at, volume = 1}) => (
  <Sequence name={`sound: ${src}`} from={at} layout="none">
    <Audio src={staticFile(`${src}.wav`)} volume={volume} />
  </Sequence>
);

const SCENES: [string, React.FC, number, number][] = [
  ["Question", Question, 0, 85],
  ["Grid", Grid, 85, 230],
  ["Curves", Curves, 315, 325],
  ["Bend", Bend, 640, 160],
  ["Result", Result, 800, 155],
  ["End", End, 955, 85],
];

const Film = () => (
  <AbsoluteFill style={{backgroundColor: "#f5f5f7", fontFamily: FONT}}>
    {SCENES.map(([name, C, from, d]) => (
      <Sequence key={name} name={name} from={from} durationInFrames={d}>
        <C />
      </Sequence>
    ))}
    {SCENES.slice(1).map(([name, , from]) => <Sfx key={name} src="whoosh" at={from - 12} />)}
    <Sfx src="beat" at={37} volume={0.6} />
    {[0, 6, 12, 18, 24].map((d, i) => <Sfx key={d} src="tick" at={101 + d} volume={0.35 + i * 0.05} />)}
    {[0, 1, 2, 3, 4, 5].map((i) => <Sfx key={i} src={`pop${i}`} at={215 + i * 7} volume={0.7} />)}
    <Sfx src="rise" at={345} volume={0.6} />
    <Sfx src="tick" at={427} volume={0.6} />
    <Sfx src="whoosh" at={551} />
    <Sfx src="pop4" at={605} />
    <Sfx src="dull" at={684} />
    <Sfx src="bloom" at={727} />
    <Sfx src="pop0" at={842} /><Sfx src="pop3" at={872} /><Sfx src="pop6" at={902} />
    <Sfx src="end" at={961} />
  </AbsoluteFill>
);

export const MyComposition = () => (
  <Composition id="LateSignals" component={Film} durationInFrames={1040} fps={30} width={1920} height={1080} />
);
