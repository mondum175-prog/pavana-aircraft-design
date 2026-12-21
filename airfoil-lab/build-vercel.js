"use strict";
const fs = require("fs");
const path = require("path");
const root = __dirname, dist = path.join(root, "dist");
fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(dist, { recursive: true });
fs.copyFileSync(path.join(root, "index.html"), path.join(dist, "index.html"));
for (const dir of ["css", "js", "assets"]) fs.cpSync(path.join(root, dir), path.join(dist, dir), { recursive: true });
console.log(`Built Airfoil Lab into ${dist}`);
