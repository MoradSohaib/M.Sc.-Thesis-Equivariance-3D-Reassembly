// Convert an SVG sized in pt (width="..pt" height="..pt") to a one-page vector PDF of the same size, with
// Chromium through Playwright. Fonts used by the SVG are embedded (here Latin Modern, from TeX Live).
//
// usage: node svg2pdf.js in.svg out.pdf
const { chromium } = require('playwright');
const fs = require('fs');

(async () => {
  const [input, output] = process.argv.slice(2);
  const svg = fs.readFileSync(input, 'utf8');
  const w = parseFloat(svg.match(/width="([\d.]+)pt"/)[1]);
  const h = parseFloat(svg.match(/height="([\d.]+)pt"/)[1]);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.setContent(`<!DOCTYPE html><html><head><style>@page{margin:0}html,body{margin:0;padding:0}
    svg{display:block}</style></head><body>${svg}</body></html>`);
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({ path: output, width: `${w / 72}in`, height: `${h / 72}in`, printBackground: true,
                   margin: { top: 0, right: 0, bottom: 0, left: 0 }, pageRanges: '1' });
  await browser.close();
  console.log(`wrote ${output} (${w} x ${h} pt)`);
})();
