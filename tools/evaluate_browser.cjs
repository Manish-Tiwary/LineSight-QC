/* Runs the exact browser residual engine on prepared benchmark frames. */
const fs = require('node:fs');
const path = require('node:path');
const vision = require('../web/engine.js');
const folder = process.argv[2];
const job = JSON.parse(fs.readFileSync(path.join(folder, 'job.json'), 'utf8'));
const read = name => fs.readFileSync(path.join(folder, name));
const ref = vision.fit(job.train.map(read));
const timings = {};
for (const method of ['standardized', 'absolute']) {
  vision.inspect(read(job.train[0]), ref, method);
  timings[method] = [];
  job.evaluate.forEach((name, i) => {
    const result = vision.inspect(read(name), ref, method);
    const bytes = Buffer.alloc(result.map.length * 4);
    result.map.forEach((value, pixel) => bytes.writeFloatLE(value, pixel * 4));
    fs.writeFileSync(path.join(folder, method + '-' + i + '.bin'), bytes);
    timings[method].push(result.ms);
  });
}
process.stdout.write(JSON.stringify(timings));
