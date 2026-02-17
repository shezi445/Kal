const form = document.getElementById('newsletter-form');
const message = document.getElementById('form-message');

if (form) {
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const emailInput = document.getElementById('email');
    const email = emailInput?.value.trim();

    if (!email) {
      message.textContent = 'Please enter a valid email address.';
      return;
    }

    message.textContent = 'Thanks for subscribing! Watch your inbox for style inspiration.';
    form.reset();
  });
}
