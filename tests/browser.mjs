import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';

const browser=await chromium.launch({channel:process.env.RED_AI_BROWSER||'msedge',headless:true,
  args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try {
  const page=await browser.newPage({viewport:{width:1340,height:824}});
  page.setDefaultTimeout(90000);
  page.on('pageerror',e=>console.error(e.message));
  page.on('console',m=>{if(m.type()==='error')console.error(m.text())});
  await page.goto(process.env.RED_AI_URL||'http://127.0.0.1:8765/');
  await page.waitForSelector('#engine.online');
  await page.waitForSelector('canvas');
  await page.waitForFunction(()=>document.querySelector('#generate').disabled===false);
  if(process.env.RED_AI_UI_BUILD){
    await page.fill('#prompt','Red robot wave');
    await page.click('#generate');
    await page.waitForSelector('#message.busy');
    await page.waitForFunction(()=>!document.querySelector('#generate').disabled);
    assert.equal(await page.locator('#message').isHidden(),true,await page.locator('#message').innerText());
  }
  await page.waitForSelector('#play:visible');
  await page.click('#play');
  await page.waitForSelector('#play:text("Pause")');
  await page.click('#play');
  await page.click('#wire');
  await page.click('#wire');
  await page.click('#reset');
  await page.screenshot({path:'outputs/workspace.png'});
  await page.click('#inspect');
  assert.match(await page.innerText('#content'),/8 bones/);
  await page.click('#close');
  const download=page.waitForEvent('download');
  await page.click('#bundle');
  assert.equal((await download).suggestedFilename(),'bundle.zip');
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:'outputs/mobile.png',fullPage:true});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  await page.click('[data-mode=image]');
  assert.equal(await page.isVisible('#input'),true);
  await page.click('[data-mode=edit]');
  assert.equal(await page.isChecked('#reuse'),true);
  console.log('3D viewport, playback, report, download and responsive controls passed');
} finally {await browser.close()}
