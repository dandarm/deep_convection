const {chromium}=require(require('path').join(require('path').dirname(process.execPath),'..','node_modules','playwright'));
const {pathToFileURL}=require('url'),assert=require('assert');
(async()=>{let b=await chromium.launch({headless:true,channel:'msedge'});try{
let p=await b.newPage({viewport:{width:1440,height:940}});let errors=[];p.on('pageerror',e=>errors.push(String(e)));p.on('requestfailed',r=>errors.push(r.url()))
await p.goto(pathToFileURL(__dirname+'/index.html').href+'#002');await p.waitForSelector('#clean[src]',{timeout:4000})
assert.equal(await p.locator('#event option').count(),100)
await p.screenshot({path:__dirname+'/gallery.png',fullPage:true})
await p.selectOption('#bg','wv');await p.waitForSelector('#base[src$="wv.png"]');await p.locator('#alpha').fill('65');assert.equal(await p.locator('#field').evaluate(e=>e.style.opacity),'0.65')
await p.click('#play');await p.waitForSelector('#ref[src$="1ref.png"]');await p.click('#play')
await p.selectOption('#event','99');await p.waitForSelector('#field[src$="100/0z.png"]');await p.click('#next');await p.waitForSelector('#field[src$="001/0z.png"]')
await p.click('a[href="metodo.html"]');await p.waitForSelector('#ripresa');assert.equal(await p.locator('h2').count(),6);assert.deepEqual(errors,[]);console.log('PASS')
}finally{await b.close()}})()


