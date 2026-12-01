const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
(async () => {
  const output = path.resolve(__dirname, '../.test-results');
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ headless:true,
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe' });
  try {
    const page = await browser.newPage({viewport:{width:1365,height:960}});
    const errors=[];
    page.on('pageerror', e=>errors.push(e.message));
    await page.goto('https://bphuc-maskcheck.hf.space', {waitUntil:'domcontentloaded'});
    await page.getByRole('button',{name:'Nhận diện ảnh',exact:true}).waitFor({timeout:30000});
    await page.screenshot({path:path.join(output,'space-desktop.png'),fullPage:true});
    assert.equal(await page.getByRole('tab',{name:'Video',exact:true}).count(),1);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(output,'space-mobile.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log('PASS: anonymous browser, public Gradio controls, mobile layout and no JS errors');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
