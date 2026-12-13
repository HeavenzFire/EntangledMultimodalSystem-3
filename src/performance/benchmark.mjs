#!/usr/bin/env node
import { performance } from "node:perf_hooks";
import { FrameBudgetEnforcer } from "./frame-budget.mjs";
import { AdaptiveQualityController } from "./adaptive-quality.mjs";
import { PerformanceProfiler } from "./profiler.mjs";

const iterations=Number(process.env.BENCH_ITERATIONS ?? 20000);
if(!Number.isInteger(iterations)||iterations<100)throw new Error("BENCH_ITERATIONS must be an integer >= 100");
const profiler=new PerformanceProfiler({now:()=>performance.now()});
const governor=new FrameBudgetEnforcer({targetFps:60,sampleWindow:120});
const quality=new AdaptiveQualityController({initial:"ultra",cooldownMs:0});
const workloads=[
  ["matrix-multiply",()=>{let x=1;for(let i=0;i<iterations;i++)x=(x*1.000001+Math.sin(i%97))%1000;return x;}],
  ["geometry-transform",()=>{let x=0;for(let i=0;i<iterations;i++){const a=i*.001;x+=Math.sin(a)*Math.cos(a)*Math.sqrt(i+1);}return x;}],
  ["allocation-churn",()=>{const a=[];for(let i=0;i<iterations/10;i++)a.push({id:i,position:[i,i*.5,-i]});return a.length;}]
];
const results=[];
for(const [name,fn] of workloads){const samples=[];for(let n=0;n<7;n++){const t=profiler.start(name);fn();samples.push(profiler.end(t));}
  samples.sort((a,b)=>a-b);results.push({workload:name,iterations,medianMs:samples[3],p95Ms:samples[6],minMs:samples[0]});}
for(let i=0;i<240;i++)governor.record(i%4===0?24:13);
quality.update(governor.snapshot(),10000);
console.log(JSON.stringify({schema:"heavenzfire.performance-benchmark.v1",runtime:process.version,platform:process.platform,arch:process.arch,generatedAt:new Date().toISOString(),frameGovernor:governor.snapshot(),adaptiveQuality:quality.current,results,profiler:profiler.report(),note:"CPU microbenchmarks only; browser frame/GPU performance must be measured on target hardware."},null,2));
profiler.dispose();
