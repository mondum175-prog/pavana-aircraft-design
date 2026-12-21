"use strict";

const fs = require("fs");
const path = require("path");

const root = __dirname;
const dist = path.join(root, "dist");
const files = ["index.html", "styles.css", "glass-theme.css", "data.js", "charts.js", "plane3d.js", "fx.js", "sky.js", "intro-flow.js"];
const assetSource = path.join(root, "assets");
const assetDestination = path.join(dist, "assets");

fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(dist, { recursive: true });

for (const file of files) {
  fs.copyFileSync(path.join(root, file), path.join(dist, file));
}

if (fs.existsSync(assetSource)) {
  fs.cpSync(assetSource, assetDestination, { recursive: true });
}

console.log(`Built PAVANA static site into ${dist}`);
