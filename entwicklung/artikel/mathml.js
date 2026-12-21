// Liest eine JSON-Liste von [tex, display] von stdin und gibt die MathML-Fassungen als JSON-Liste aus.
// Aufruf: NODE_PATH=<ordner mit node_modules> node artikel/mathml.js < formeln.json
const katex = require('katex');
let input = '';
process.stdin.on('data', (c) => { input += c; });
process.stdin.on('end', () => {
  const items = JSON.parse(input);
  const out = items.map(([tex, display]) => katex.renderToString(tex, {
    output: 'mathml', displayMode: display, throwOnError: true, strict: 'ignore',
  }));
  process.stdout.write(JSON.stringify(out));
});
