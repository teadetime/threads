// Generates fake .threads.json event logs for tuning the viewer.
//   node scripts/gen-fake.mjs
// Writes into viewer/public/data/.

import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "viewer", "public", "data");
mkdirSync(OUT, { recursive: true });

const SPEAKERS = [
  { id: "you", name: "You", color: "#7dd3fc" },
  { id: "sam", name: "Sam", color: "#fca5a5" },
];

// ---------------------------------------------------------------------------
// Tiny DSL -> event log
// ---------------------------------------------------------------------------
const N = (id, parent, label, specificity, by, summary = "") => ({ k: "new", id, parent, label, specificity, by, summary, rel: "deepen" });
const NL = (...a) => ({ ...N(...a), rel: "lateral" });
const GO = (id) => ({ k: "go", id });
const SAY = (sp, text, d) => ({ k: "say", sp, text, d });
const ASSOC = (a, b, why) => ({ k: "assoc", a, b, why });
const ASIDE = (label) => ({ k: "aside", label });
const RELABEL = (id, label) => ({ k: "relabel", id, label });

function compile(script, { title, pad = 6 }) {
  const events = [];
  let t = 0;
  let current = null;
  for (const s of script) {
    switch (s.k) {
      case "new":
        events.push({ t, type: "node_create", id: s.id, parent: s.parent, rel: s.rel, label: s.label, summary: s.summary, specificity: s.specificity, by: s.by });
        break;
      case "go":
        current = s.id;
        events.push({ t, type: "visit", node: s.id });
        break;
      case "say": {
        const words = s.text.split(/\s+/).length;
        const d = s.d ?? words * 0.42 + pad; // padding stands in for surrounding chatter
        events.push({ t, type: "utterance", speaker: s.sp, text: s.text, t_end: +(t + d).toFixed(2) });
        t = +(t + d).toFixed(2);
        break;
      }
      case "assoc":
        events.push({ t, type: "assoc", a: s.a, b: s.b, why: s.why, weight: 0.7 });
        break;
      case "aside":
        events.push({ t, type: "aside", node: current, label: s.label });
        break;
      case "relabel":
        events.push({ t, type: "relabel", node: s.id, label: s.label });
        break;
    }
  }
  return { version: 1, meta: { title, duration: t, speakers: SPEAKERS, fake: true }, events };
}

// ---------------------------------------------------------------------------
// Scripted two-person conversation (work -> internships -> summer -> breakup
// -> relationships, then back up to a friend's internship)
// ---------------------------------------------------------------------------
const catchup = [
  N("root", null, "Catching up", 0.05, "sam", "Two friends catching up after a few months"),
  GO("root"),
  SAY("sam", "Okay it's been forever. What's going on with you?"),
  SAY("you", "Honestly mostly work. It's been a lot."),
  N("work", "root", "Work", 0.15, "you"),
  GO("work"),
  SAY("sam", "Good a lot or bad a lot?"),
  SAY("you", "Both? We just got a batch of interns starting."),
  N("internships", "work", "Internships", 0.3, "you"),
  GO("internships"),
  SAY("sam", "Wait, interns in December?"),
  SAY("you", "Winter co-op. One of them rewrote our test harness in a week."),
  SAY("sam", "That's more than I did my entire internship."),
  SAY("you", "Ha. Mine wasn't much better, the Boston one."),
  N("my_summer", "internships", "Your Boston summer", 0.5, "you"),
  GO("my_summer"),
  SAY("sam", "The sublet above the bakery!"),
  SAY("you", "Yes. I smelled like croissants for three months."),
  SAY("sam", "Wasn't that also the summer you and Riley broke up?"),
  N("breakup", "my_summer", "The breakup with Riley", 0.75, "sam"),
  GO("breakup"),
  SAY("you", "Ha, yeah. Boston was kind of the end of that."),
  SAY("sam", "I never actually heard what happened."),
  SAY("you", "Nothing dramatic. We just stopped calling."),
  SAY("sam", "The slow fade."),
  N("slow_fade", "breakup", "The slow fade", 0.85, "sam"),
  GO("slow_fade"),
  SAY("you", "Exactly. Which is worse than a fight, honestly."),
  SAY("sam", "Hard disagree. A fight is way worse."),
  // Lateral: a new direction, broader than the breakup it came out of.
  NL("relationships", "slow_fade", "How relationships end", 0.4, "sam"),
  GO("relationships"),
  SAY("sam", "With a fight at least you know where you stand."),
  SAY("you", "Sure, but then it's messy forever."),
  SAY("sam", "I think distance is the real killer though."),
  N("long_distance", "relationships", "Long distance", 0.6, "sam"),
  GO("long_distance"),
  SAY("you", "You did long distance with Morgan right?"),
  SAY("sam", "Eight months. Basically a phone relationship."),
  SAY("you", "Did you do the scheduled call thing?"),
  N("sunday_calls", "long_distance", "Scheduled Sunday calls", 0.8, "you"),
  GO("sunday_calls"),
  SAY("sam", "Every Sunday at 7. By the end it felt like a meeting."),
  SAY("you", "That's exactly what happened with Riley. Status updates."),
  ASSOC("sunday_calls", "slow_fade", "calls turned into status updates"),
  N("status_updates", "sunday_calls", "Calls as status updates", 0.9, "you"),
  GO("status_updates"),
  SAY("sam", "'Work was fine. How was work.' Brutal."),
  SAY("you", "Okay this is bleak. We were talking about interns."),
  // Backtrack up to internships, new train of thought from the same parent idea.
  GO("internships"),
  SAY("sam", "Right! My internship was the opposite of yours."),
  N("sam_internship", "internships", "Sam's internship", 0.55, "sam"),
  GO("sam_internship"),
  SAY("you", "The warehouse startup?"),
  SAY("sam", "Eleven people. I was the entire QA department."),
  SAY("you", "Did they pay you in equity?"),
  N("equity", "sam_internship", "Startup equity", 0.7, "you"),
  GO("equity"),
  SAY("sam", "They offered. Thank god I took the cash."),
  SAY("you", "Smart. Did they ever get acquired?"),
  SAY("sam", "For basically nothing. Common stock was worth zero."),
  N("vesting", "equity", "Vesting cliffs", 0.85, "you"),
  GO("vesting"),
  SAY("you", "And there's usually a one-year cliff anyway."),
  SAY("sam", "Wait, what's a cliff exactly?"),
  SAY("you", "Nothing until a year, then a chunk, then monthly."),
  SAY("sam", "So nobody quits at month eleven."),
  N("month_eleven", "vesting", "Quitting at month eleven", 0.95, "sam"),
  GO("month_eleven"),
  SAY("you", "My old coworker literally did that. Quit at eleven and a half months."),
  SAY("sam", "Why?!"),
  SAY("you", "Got an offer that couldn't wait. Left like forty grand on the table."),
  RELABEL("sam_internship", "Sam's warehouse startup"),
  GO("sam_internship"),
  SAY("sam", "Our CEO would've loved that. Saves him money."),
  SAY("you", "Was he the 2am Slack guy?"),
  N("manager", "sam_internship", "The 2am-Slack CEO", 0.75, "you"),
  GO("manager"),
  SAY("sam", "Every night. Just 'thoughts?' No context."),
  SAY("you", "Thoughts on what?"),
  SAY("sam", "Nobody ever knew."),
  ASIDE("Ordering food"),
  SAY("you", "Hold on, should we order food? I'm starving.", 5),
  SAY("sam", "Thai again?", 3),
  SAY("you", "Thai again.", 3),
  GO("work"),
  SAY("you", "Anyway, the other work news: return to office, four days a week."),
  N("rto", "work", "Return to office", 0.45, "you"),
  GO("rto"),
  SAY("sam", "Four days is wild."),
  SAY("you", "And there are fewer desks than people."),
  N("hot_desk", "rto", "Hot desking", 0.7, "you"),
  GO("hot_desk"),
  SAY("sam", "So it's musical chairs."),
  SAY("you", "I carry a monitor around in my backpack now."),
  SAY("sam", "A monitor?"),
  SAY("you", "A small one! It's USB-C!"),
  NL("ski", "root", "Ski trip plans", 0.3, "sam"),
  GO("ski"),
  SAY("sam", "Okay, more importantly. Ski trip. Are we doing it?"),
  SAY("you", "Yes. Weekend of the 24th?"),
  N("cabin", "ski", "Booking the cabin", 0.6, "you"),
  GO("cabin"),
  SAY("sam", "Same cabin as last year?"),
  SAY("you", "It's open, but it went up like 40 percent."),
  SAY("sam", "The one with the broken hot tub?"),
  N("hot_tub", "cabin", "The broken hot tub", 0.85, "sam"),
  GO("hot_tub"),
  SAY("you", "They say they fixed it."),
  SAY("sam", "They said that last year."),
  SAY("sam", "Also isn't that the town Riley's family is from?"),
  ASSOC("hot_tub", "breakup", "callback: Riley's family's town"),
  SAY("you", "Do not start."),
  GO("ski"),
  SAY("you", "Bigger problem: who's driving?"),
  N("driving", "ski", "Who's driving", 0.75, "you"),
  GO("driving"),
  SAY("sam", "My car fits four with no gear."),
  SAY("you", "Rental van?"),
  SAY("sam", "I am not doing six hours in a rental van again."),
  SAY("you", "That was ONE time."),
  // Long backtrack to a train of thought from ~8 minutes ago.
  GO("relationships"),
  SAY("sam", "Okay, speaking of Riley. I actually have news."),
  N("sam_new", "relationships", "Sam's new person", 0.75, "sam"),
  GO("sam_new"),
  SAY("you", "WHAT."),
  SAY("sam", "Six weeks. I wanted to make sure it was real first."),
  SAY("you", "Long distance?"),
  ASSOC("sam_new", "long_distance", "asks if it's long distance"),
  SAY("sam", "Ten minutes away. I learned my lesson."),
  SAY("you", "Okay, so when do I meet them?"),
  SAY("sam", "...Ski trip?"),
  N("meet_on_trip", "sam_new", "Bringing them on the trip", 0.85, "sam"),
  GO("meet_on_trip"),
  ASSOC("meet_on_trip", "ski", "new person joins the ski trip"),
  SAY("you", "Bold. A cabin with a broken hot tub as the first hangout."),
  SAY("sam", "Ultimate test honestly."),
  SAY("you", "Okay, I'm booking it tonight. Food's here."),
];

// ---------------------------------------------------------------------------
// Procedural long conversation: seeded random walk over a growing tree
// ---------------------------------------------------------------------------
function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomWalk({ seed = 7, seconds = 7200 } = {}) {
  const rnd = mulberry32(seed);
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const ADJ = ["Weird", "Old", "New", "Secret", "Failed", "Best", "Worst", "Tiny", "Expensive", "Late-night", "Accidental", "Ongoing"];
  const NOUN = ["roommate saga", "job offer", "road trip", "apartment hunt", "podcast", "diet", "band", "side project", "wedding", "grad school", "landlord", "bike", "concert", "family dinner", "tax return", "garden", "dog", "group chat", "marathon", "camera", "recipe", "election", "museum", "flight", "game night"];
  const script = [N("r", null, "Hanging out", 0.05, "you"), GO("r")];
  const parent = { r: null };
  const spec = { r: 0.05 };
  const ids = ["r"];
  let cur = "r";
  let n = 0, t = 0, momentum = 0, speaker = 0;
  const newNode = (par, s, lateral) => {
    const id = `n${++n}`;
    parent[id] = par;
    spec[id] = Math.min(0.98, Math.max(0.05, s));
    ids.push(id);
    script.push((lateral ? NL : N)(id, par, `${pick(ADJ)} ${pick(NOUN)}`, +spec[id].toFixed(2), SPEAKERS[speaker].id));
    return id;
  };
  while (t < seconds) {
    const r = rnd();
    // Momentum: once we start going deeper we tend to keep going (chains of 3-5).
    if (r < 0.28 + momentum) { cur = newNode(cur, spec[cur] + 0.06 + rnd() * 0.12, false); momentum = 0.35; }
    else if (r < 0.4 + momentum && parent[cur]) { cur = newNode(cur, spec[cur] - 0.15 - rnd() * 0.2, true); momentum = 0.15; } // lateral off-shoot
    else {
      momentum = 0;
      if (r < 0.75) { let k = 1 + Math.floor(rnd() * 3); while (k-- > 0 && parent[cur]) cur = parent[cur]; } // backtrack up
      else if (r < 0.85) cur = pick(ids); // jump back to something from earlier
      else if (r < 0.9) script.push(ASIDE(pick(["Refills", "Bathroom break", "Phone call", "Ordering food", "Dog barking"])));
      else if (ids.length > 4) script.push(ASSOC(cur, pick(ids), "random association"));
    }
    script.push(GO(cur));
    // Back-and-forth: 3-8 short alternating turns, occasionally the same person twice.
    const turns = 3 + Math.floor(rnd() * 6);
    for (let i = 0; i < turns; i++) {
      if (rnd() > 0.15) speaker = 1 - speaker;
      const d = 3 + rnd() * 9;
      t += d;
      script.push(SAY(SPEAKERS[speaker].id, "…", +d.toFixed(1)));
    }
  }
  return compile(script, { title: "Random 2h walk (stress test)" });
}

const files = {
  "catchup.threads.json": compile(catchup, { title: "Catching up (scripted)" }),
  "long-random.threads.json": randomWalk(),
};
for (const [name, log] of Object.entries(files)) {
  writeFileSync(join(OUT, name), JSON.stringify(log, null, 1));
  const nodes = log.events.filter((e) => e.type === "node_create").length;
  console.log(`${name}: ${nodes} topics, ${(log.meta.duration / 60).toFixed(1)} min`);
}
writeFileSync(join(OUT, "index.json"), JSON.stringify(Object.keys(files)));
