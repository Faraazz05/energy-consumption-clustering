/**
 * Visual Effects and Animations
 * Handles particle effects, transitions, and UI animations
 */

// Particle system configuration
const PARTICLE_CONFIG = {
  default: {
    particles: {
      number: { value: 80, density: { enable: true, value_area: 800 } },
      color: { value: '#64ffda' },
      shape: { type: 'circle', stroke: { width: 0 } },
      opacity: { value: 0.5, random: false, anim: { enable: false } },
      size: { value: 3, random: true, anim: { enable: false } },
      line_linked: { 
        enable: true, 
        distance: 150, 
        color: '#64ffda', 
        opacity: 0.4, 
        width: 1 
      },
      move: { 
        enable: true, 
        speed: 6, 
        direction: 'none', 
        random: false, 
        straight: false, 
        out_mode: 'out', 
        bounce: false 
      }
    },
    interactivity: {
      detect_on: 'canvas',
      events: { 
        onhover: { enable: true, mode: 'repulse' }, 
        onclick: { enable: true, mode: 'push' }, 
        resize: true 
      },
      modes: { 
        grab: { distance: 400, line_linked: { opacity: 1 } }, 
        bubble: { distance: 400, size: 40, duration: 2, opacity: 8, speed: 3 }, 
        repulse: { distance: 200, duration: 0.4 }, 
        push: { particles_nb: 4 }, 
        remove: { particles_nb: 2 } 
      }
    },
    retina_detect: true
  },
  
  minimal: {
    particles: {
      number: { value: 50, density: { enable: true, value_area: 1000 } },
      color: { value: '#64ffda' },
      shape: { type: 'circle' },
      opacity: { value: 0.3, random: true },
      size: { value: 2, random: true },
      line_linked: { enable: false },
      move: { enable: true, speed: 2, direction: 'none', random: true }
    },
    interactivity: {
      detect_on: 'canvas',
      events: { onhover: { enable: false }, onclick: { enable: false } }
    },
    retina_detect: true
  },
  
  dense: {
    particles: {
      number: { value: 120, density: { enable: true, value_area: 600 } },
      color: { value: ['#64ffda', '#4ecdc4', '#45b7d1'] },
      shape: { type: 'circle' },
      opacity: { value: 0.4, random: true },
      size: { value: 4, random: true },
      line_linked: { 
        enable: true, 
        distance: 120, 
        color: '#64ffda', 
        opacity: 0.3, 
        width: 1 
      },
      move: { enable: true, speed: 4, direction: 'none', random: true }
    },
    interactivity: {
      detect_on: 'canvas',
      events: { onhover: { enable: true, mode: 'grab' } }
    },
    retina_detect: true
  }
};

class EffectsManager {
  constructor() {
    this.activeEffects = new Map();
    this.animationQueue = [];
    this.isAnimating = false;
  }

  // Initialize particle system
  initParticles(containerId = 'particles-js', config = 'default') {
    if (typeof particlesJS !== 'undefined') {
      const particleConfig = PARTICLE_CONFIG[config] || PARTICLE_CONFIG.default;
      particlesJS(containerId, particleConfig);
      this.activeEffects.set(containerId, { type: 'particles', config: particleConfig });
    }
  }

  // Update particle configuration
  updateParticles(containerId, newConfig) {
    if (this.activeEffects.has(containerId)) {
      particlesJS(containerId, newConfig);
      this.activeEffects.set(containerId, { type: 'particles', config: newConfig });
    }
  }

  // Animate number counter
  animateCounter(element, target, duration = 2000, suffix = '') {
    if (!element) return;
    
    const start = parseInt(element.textContent.replace(/[^\d]/g, '')) || 0;
    const increment = (target - start) / (duration / 16);
    let current = start;
    
    const animate = () => {
      current += increment;
      if ((increment > 0 && current >= target) || (increment < 0 && current <= target)) {
        current = target;
        element.textContent = Math.floor(current).toLocaleString() + suffix;
        return;
      }
      element.textContent = Math.floor(current).toLocaleString() + suffix;
      requestAnimationFrame(animate);
    };
    
    requestAnimationFrame(animate);
  }

  // Fade in element
  fadeIn(element, duration = 500) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.style.opacity = '0';
      element.style.transition = `opacity ${duration}ms ease-in-out`;
      
      // Trigger reflow
      element.offsetHeight;
      
      element.style.opacity = '1';
      
      setTimeout(() => {
        element.style.transition = '';
        resolve();
      }, duration);
    });
  }

  // Fade out element
  fadeOut(element, duration = 500) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.style.transition = `opacity ${duration}ms ease-in-out`;
      element.style.opacity = '0';
      
      setTimeout(() => {
        element.style.transition = '';
        resolve();
      }, duration);
    });
  }

  // Slide up animation
  slideUp(element, duration = 400) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      const height = element.scrollHeight;
      element.style.height = height + 'px';
      element.style.overflow = 'hidden';
      element.style.transition = `height ${duration}ms ease-in-out`;
      
      requestAnimationFrame(() => {
        element.style.height = '0';
      });
      
      setTimeout(() => {
        element.style.display = 'none';
        element.style.height = '';
        element.style.overflow = '';
        element.style.transition = '';
        resolve();
      }, duration);
    });
  }

  // Slide down animation
  slideDown(element, duration = 400) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.style.display = 'block';
      element.style.height = '0';
      element.style.overflow = 'hidden';
      
      const height = element.scrollHeight;
      element.style.transition = `height ${duration}ms ease-in-out`;
      
      requestAnimationFrame(() => {
        element.style.height = height + 'px';
      });
      
      setTimeout(() => {
        element.style.height = '';
        element.style.overflow = '';
        element.style.transition = '';
        resolve();
      }, duration);
    });
  }

  // Scale animation
  scale(element, fromScale = 0, toScale = 1, duration = 300) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.style.transform = `scale(${fromScale})`;
      element.style.transition = `transform ${duration}ms ease-out`;
      
      requestAnimationFrame(() => {
        element.style.transform = `scale(${toScale})`;
      });
      
      setTimeout(() => {
        element.style.transition = '';
        resolve();
      }, duration);
    });
  }

  // Pulse effect
  pulse(element, intensity = 1.1, duration = 600) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.style.transition = `transform ${duration / 2}ms ease-in-out`;
      element.style.transform = `scale(${intensity})`;
      
      setTimeout(() => {
        element.style.transform = 'scale(1)';
        
        setTimeout(() => {
          element.style.transition = '';
          resolve();
        }, duration / 2);
      }, duration / 2);
    });
  }

  // Shake animation
  shake(element, intensity = 10, duration = 500) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      const originalTransform = element.style.transform;
      const animation = element.animate([
        { transform: `translateX(0px) ${originalTransform}` },
        { transform: `translateX(-${intensity}px) ${originalTransform}` },
        { transform: `translateX(${intensity}px) ${originalTransform}` },
        { transform: `translateX(-${intensity}px) ${originalTransform}` },
        { transform: `translateX(${intensity}px) ${originalTransform}` },
        { transform: `translateX(0px) ${originalTransform}` }
      ], {
        duration: duration,
        easing: 'ease-in-out'
      });
      
      animation.onfinish = () => resolve();
    });
  }

  // Typewriter effect
  typewriter(element, text, speed = 50) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      element.textContent = '';
      let i = 0;
      
      const type = () => {
        if (i < text.length) {
          element.textContent += text.charAt(i);
          i++;
          setTimeout(type, speed);
        } else {
          resolve();
        }
      };
      
      type();
    });
  }

  // Loading dots animation
  animateLoadingDots(element, dotCount = 3, interval = 500) {
    if (!element) return null;
    
    let currentDots = 0;
    const baseText = element.textContent.replace(/\.+$/, '');
    
    const animate = () => {
      currentDots = (currentDots + 1) % (dotCount + 1);
      element.textContent = baseText + '.'.repeat(currentDots);
    };
    
    const intervalId = setInterval(animate, interval);
    this.activeEffects.set(element, { type: 'loadingDots', intervalId });
    
    return intervalId;
  }

  // Stop loading dots
  stopLoadingDots(element) {
    if (!element) return;
    
    const effect = this.activeEffects.get(element);
    if (effect && effect.type === 'loadingDots') {
      clearInterval(effect.intervalId);
      this.activeEffects.delete(element);
    }
  }

  // Ripple effect
  createRipple(element, event) {
    if (!element) return;
    
    const ripple = document.createElement('span');
    const rect = element.getBoundingClientRect();
    const size = Math.max(rect.width, rect.height);
    const x = event.clientX - rect.left - size / 2;
    const y = event.clientY - rect.top - size / 2;
    
    ripple.className = 'ripple-effect';
    ripple.style.cssText = `
      position: absolute;
      width: ${size}px;
      height: ${size}px;
      left: ${x}px;
      top: ${y}px;
      background: rgba(100, 255, 218, 0.3);
      border-radius: 50%;
      transform: scale(0);
      animation: ripple 600ms ease-out;
      pointer-events: none;
    `;
    
    // Add ripple styles if not already present
    if (!document.querySelector('#ripple-styles')) {
      const style = document.createElement('style');
      style.id = 'ripple-styles';
      style.textContent = `
        @keyframes ripple {
          to {
            transform: scale(2);
            opacity: 0;
          }
        }
        .ripple-container {
          position: relative;
          overflow: hidden;
        }
      `;
      document.head.appendChild(style);
    }
    
    element.style.position = 'relative';
    element.style.overflow = 'hidden';
    element.appendChild(ripple);
    
    setTimeout(() => {
      ripple.remove();
    }, 600);
  }

  // Parallax effect
  initParallax(elements, speed = 0.5) {
    if (!elements.length) return;
    
    const handleScroll = () => {
      const scrolled = window.pageYOffset;
      
      elements.forEach(element => {
        const rate = scrolled * speed;
        element.style.transform = `translateY(${rate}px)`;
      });
    };
    
    window.addEventListener('scroll', handleScroll);
    this.activeEffects.set('parallax', { type: 'parallax', handler: handleScroll });
  }

  // Intersection observer animations
  initScrollAnimations() {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('animate-in');
        }
      });
    }, {
      threshold: 0.1,
      rootMargin: '0px 0px -50px 0px'
    });
    
    // Observe elements with animation classes
    const animatedElements = document.querySelectorAll('[data-animate]');
    animatedElements.forEach(el => observer.observe(el));
    
    this.activeEffects.set('scrollAnimations', { type: 'scrollAnimations', observer });
  }

  // Progress bar animation
  animateProgress(element, targetPercent, duration = 1000) {
    if (!element) return Promise.resolve();
    
    return new Promise(resolve => {
      let currentPercent = 0;
      const increment = targetPercent / (duration / 16);
      
      const animate = () => {
        currentPercent += increment;
        if (currentPercent >= targetPercent) {
          currentPercent = targetPercent;
          element.style.width = `${currentPercent}%`;
          resolve();
          return;
        }
        element.style.width = `${currentPercent}%`;
        requestAnimationFrame(animate);
      };
      
      requestAnimationFrame(animate);
    });
  }

  // Cleanup all effects
  cleanup() {
    this.activeEffects.forEach((effect, key) => {
      switch (effect.type) {
        case 'loadingDots':
          clearInterval(effect.intervalId);
          break;
        case 'parallax':
          window.removeEventListener('scroll', effect.handler);
          break;
        case 'scrollAnimations':
          effect.observer.disconnect();
          break;
      }
    });
    this.activeEffects.clear();
  }

  // Chain multiple animations
  async chainAnimations(...animations) {
    for (const animation of animations) {
      await animation();
    }
  }

  // Run animations in parallel
  async parallelAnimations(...animations) {
    await Promise.all(animations.map(animation => animation()));
  }
}

// Utility functions for common effects
const Effects = {
  // Show notification with animation
  showNotification(message, type = 'info', duration = 5000) {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
      <div class="notification-content">
        <i class="fas fa-${this.getNotificationIcon(type)}"></i>
        <span>${message}</span>
        <button class="notification-close">×</button>
      </div>
    `;
    
    // Add styles if not present
    if (!document.querySelector('#notification-styles')) {
      const style = document.createElement('style');
      style.id = 'notification-styles';
      style.textContent = `
        .notification {
          position: fixed;
          top: 20px;
          right: 20px;
          padding: 1rem 1.5rem;
          border-radius: 8px;
          color: white;
          z-index: 10000;
          transform: translateX(400px);
          transition: transform 0.3s ease;
          max-width: 400px;
        }
        .notification-info { background: #64ffda; color: #0a192f; }
        .notification-success { background: #4ade80; }
        .notification-warning { background: #fbbf24; }
        .notification-error { background: #f87171; }
        .notification-content { display: flex; align-items: center; gap: 0.5rem; }
        .notification-close { background: none; border: none; color: inherit; font-size: 1.2rem; margin-left: auto; cursor: pointer; }
        .notification.show { transform: translateX(0); }
      `;
      document.head.appendChild(style);
    }
    
    document.body.appendChild(notification);
    
    // Animate in
    requestAnimationFrame(() => {
      notification.classList.add('show');
    });
    
    // Auto remove
    const removeNotification = () => {
      notification.style.transform = 'translateX(400px)';
      setTimeout(() => notification.remove(), 300);
    };
    
    notification.querySelector('.notification-close').onclick = removeNotification;
    
    if (duration > 0) {
      setTimeout(removeNotification, duration);
    }
    
    return notification;
  },

  getNotificationIcon(type) {
    const icons = {
      info: 'info-circle',
      success: 'check-circle',
      warning: 'exclamation-triangle',
      error: 'times-circle'
    };
    return icons[type] || 'info-circle';
  },

  // Smooth scroll to element
  scrollToElement(element, offset = 0, duration = 800) {
    if (!element) return;
    
    const targetPosition = element.offsetTop - offset;
    const startPosition = window.pageYOffset;
    const distance = targetPosition - startPosition;
    let startTime = null;
    
    const animation = (currentTime) => {
      if (startTime === null) startTime = currentTime;
      const timeElapsed = currentTime - startTime;
      const run = this.easeInOutQuad(timeElapsed, startPosition, distance, duration);
      window.scrollTo(0, run);
      if (timeElapsed < duration) requestAnimationFrame(animation);
    };
    
    requestAnimationFrame(animation);
  },

  // Easing function
  easeInOutQuad(t, b, c, d) {
    t /= d / 2;
    if (t < 1) return c / 2 * t * t + b;
    t--;
    return -c / 2 * (t * (t - 2) - 1) + b;
  }
};

// Global effects manager instance
const effectsManager = new EffectsManager();

// Auto-initialize on DOM ready
document.addEventListener('DOMContentLoaded', () => {
  // Initialize particles if container exists
  if (document.getElementById('particles-js')) {
    effectsManager.initParticles();
  }
  
  // Initialize scroll animations
  effectsManager.initScrollAnimations();
  
  // Add ripple effect to buttons
  document.addEventListener('click', (e) => {
    if (e.target.classList.contains('btn') || e.target.closest('.btn')) {
      const button = e.target.classList.contains('btn') ? e.target : e.target.closest('.btn');
      effectsManager.createRipple(button, e);
    }
  });
});

// Export to global scope
window.EffectsManager = EffectsManager;
window.effectsManager = effectsManager;
window.Effects = Effects;