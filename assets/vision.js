// Rotate landscapes across all pages with the research vision footer.
(() => {
  const picture = document.getElementById('random-mountain-picture');
  if (!picture) return;
  const image = picture.querySelector('img');
  const landscapes = [
    ['background.jpeg',50], ['background-mountain.png',50],
    ['footer-fjord.webp',32], ['footer-dunes.webp',63],
    ['footer-coast.webp',17], ['footer-rings.webp',84],
    ['footer-forest.webp',30], ['footer-volcano.webp',86],
    ['footer-bamboo.webp',18], ['footer-whale.webp',22]
  ];

  // Use site-relative keys for the history, and resolve files next to the fallback image.
  const key = 'footer-landscapes-seen-v1';
  const id = ([file]) => 'images/experience/' + file;
  let seen = [];
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(saved)) seen = saved;
  } catch (_) {}
  let choices = landscapes.filter(item => !seen.includes(id(item)));
  if (!choices.length) {
    choices = landscapes.filter(item => id(item) !== seen[seen.length-1]);
    seen = [];
  }
  const selected = choices[Math.floor(Math.random()*choices.length)];
  seen.push(id(selected));
  try { localStorage.setItem(key,JSON.stringify(seen)); } catch (_) {}

  const [file,focus] = selected;
  image.style.objectPosition = focus + '% center';
  if (file !== 'background.jpeg') {
    image.src = new URL(file,image.src).href;
    picture.querySelector('source').remove();
  }
})();
