// static/js/script.js
document.addEventListener('DOMContentLoaded', function() {
    // Initialize the application
    initApp();
});

function initApp() {
    // Form elements
    const form = document.querySelector('form');
    const submitBtn = form?.querySelector('.submit-btn');
    const resultDiv = document.querySelector('.result');
    const loadingDiv = document.querySelector('.loading');
    
    // If we're on the results page, show animation
    if (resultDiv && resultDiv.style.display === 'block') {
        animateResult();
    }
    
    // Form submission handler
    if (form) {
        form.addEventListener('submit', handleFormSubmit);
    }
    
    // Add real-time validation
    addRealTimeValidation();
    
    // Add feature tips
    addFeatureTips();
    
    // Initialize price estimator
    initPriceEstimator();
}

function handleFormSubmit(e) {
    e.preventDefault();
    
    const form = e.target;
    const submitBtn = form.querySelector('.submit-btn');
    const loadingDiv = document.querySelector('.loading');
    const resultDiv = document.querySelector('.result');
    
    // Show loading state
    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Predicting...';
    }
    
    if (loadingDiv) {
        loadingDiv.style.display = 'block';
    }
    
    if (resultDiv) {
        resultDiv.style.display = 'none';
    }
    
    // Validate form
    if (!validateForm(form)) {
        resetFormState(submitBtn, loadingDiv);
        showError('Please fill all fields correctly');
        return;
    }
    
    // Submit form
    submitForm(form)
        .then(() => {
            resetFormState(submitBtn, loadingDiv);
        })
        .catch(error => {
            resetFormState(submitBtn, loadingDiv);
            showError('An error occurred while predicting the price');
            console.error('Form submission error:', error);
        });
}

function validateForm(form) {
    const requiredFields = form.querySelectorAll('[required]');
    let isValid = true;
    
    requiredFields.forEach(field => {
        if (!field.value.trim()) {
            isValid = false;
            highlightField(field, false);
        } else {
            highlightField(field, true);
        }
    });
    
    // Validate numeric fields
    const screenSize = form.querySelector('#screen_size');
    const ageYears = form.querySelector('#age_years');
    
    if (screenSize && (screenSize.value < 10 || screenSize.value > 20)) {
        highlightField(screenSize, false);
        isValid = false;
    }
    
    if (ageYears && (ageYears.value < 0 || ageYears.value > 20)) {
        highlightField(ageYears, false);
        isValid = false;
    }
    
    return isValid;
}

function highlightField(field, isValid) {
    if (isValid) {
        field.style.borderColor = '#28a745';
        field.style.boxShadow = '0 0 0 3px rgba(40, 167, 69, 0.1)';
    } else {
        field.style.borderColor = '#dc3545';
        field.style.boxShadow = '0 0 0 3px rgba(220, 53, 69, 0.1)';
    }
    
    // Remove highlighting after 3 seconds
    setTimeout(() => {
        field.style.borderColor = '';
        field.style.boxShadow = '';
    }, 3000);
}

function submitForm(form) {
    return new Promise((resolve, reject) => {
        const formData = new FormData(form);
        
        fetch(form.action, {
            method: 'POST',
            body: formData,
            headers: {
                'Accept': 'text/html'
            }
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.text();
        })
        .then(html => {
            // Create a temporary div to parse the HTML response
            const tempDiv = document.createElement('div');
            tempDiv.innerHTML = html;
            
            // Extract the result container
            const newResult = tempDiv.querySelector('.result');
            const currentResult = document.querySelector('.result');
            
            if (newResult && currentResult) {
                currentResult.innerHTML = newResult.innerHTML;
                currentResult.style.display = 'block';
                animateResult();
            }
            
            resolve();
        })
        .catch(error => {
            reject(error);
        });
    });
}

function resetFormState(submitBtn, loadingDiv) {
    if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = 'Predict Price';
    }
    
    if (loadingDiv) {
        loadingDiv.style.display = 'none';
    }
}

function showError(message) {
    const resultDiv = document.querySelector('.result');
    if (resultDiv) {
        resultDiv.innerHTML = `
            <div class="error">
                <h3>❌ Error</h3>
                <p>${message}</p>
            </div>
        `;
        resultDiv.style.display = 'block';
    }
}

function animateResult() {
    const resultDiv = document.querySelector('.result');
    const priceElement = resultDiv?.querySelector('.prediction-price');
    
    if (priceElement) {
        // Animate counting up if it's a price
        const priceText = priceElement.textContent;
        const priceMatch = priceText.match(/[\d,]+\.?\d*/);
        
        if (priceMatch) {
            const finalPrice = parseFloat(priceMatch[0].replace(/,/g, ''));
            animateValue(priceElement, 0, finalPrice, 2000);
        }
    }
}

function animateValue(element, start, end, duration) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        const value = Math.floor(progress * (end - start) + start);
        
        // Format number with commas
        element.textContent = element.textContent.replace(
            /[\d,]+\.?\d*/,
            value.toLocaleString('en-IN', { maximumFractionDigits: 0 })
        );
        
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}

function addRealTimeValidation() {
    const form = document.querySelector('form');
    if (!form) return;
    
    const inputs = form.querySelectorAll('input, select');
    
    inputs.forEach(input => {
        input.addEventListener('blur', function() {
            validateField(this);
        });
        
        input.addEventListener('input', function() {
            // Clear error state when user starts typing
            if (this.style.borderColor === 'rgb(220, 53, 69)') {
                this.style.borderColor = '';
                this.style.boxShadow = '';
            }
        });
    });
}

function validateField(field) {
    if (field.hasAttribute('required') && !field.value.trim()) {
        highlightField(field, false);
        return false;
    }
    
    if (field.type === 'number') {
        const min = parseFloat(field.getAttribute('min')) || -Infinity;
        const max = parseFloat(field.getAttribute('max')) || Infinity;
        const value = parseFloat(field.value);
        
        if (isNaN(value) || value < min || value > max) {
            highlightField(field, false);
            return false;
        }
    }
    
    highlightField(field, true);
    return true;
}

function addFeatureTips() {
    const tips = {
        brand: "Premium brands like Apple typically have higher prices",
        processor: "Higher-end processors (i7, i9, Ryzen 7) significantly impact performance and price",
        ram_gb: "More RAM improves multitasking capability",
        storage_gb: "Larger storage is essential for storing files, games, and applications",
        storage_type: "NVMe SSD > SATA SSD > HDD in terms of speed and price",
        graphics: "Dedicated graphics cards are crucial for gaming and graphic design",
        condition: "New devices have the highest value, while used devices are more affordable",
        age_years: "Older devices typically have lower prices due to wear and technology advancements"
    };
    
    // Add tooltips (you can enhance this with a proper tooltip library)
    Object.keys(tips).forEach(fieldId => {
        const field = document.getElementById(fieldId);
        if (field) {
            field.title = tips[fieldId];
        }
    });
}

function initPriceEstimator() {
    // Simple client-side price estimation based on selected features
    const form = document.querySelector('form');
    if (!form) return;
    
    const estimateDisplay = document.createElement('div');
    estimateDisplay.className = 'price-estimate';
    estimateDisplay.style.cssText = `
        text-align: center;
        margin: 20px 0;
        padding: 15px;
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-radius: 10px;
        border-left: 4px solid #ffc107;
        display: none;
    `;
    
    form.parentNode.insertBefore(estimateDisplay, form);
    
    // Update estimate when form values change
    form.addEventListener('input', updatePriceEstimate);
    form.addEventListener('change', updatePriceEstimate);
    
    function updatePriceEstimate() {
        const estimate = calculateEstimate();
        if (estimate > 0) {
            estimateDisplay.innerHTML = `
                <strong>💰 Quick Estimate:</strong> 
                <span style="color: #e67e22; font-weight: bold;">
                    ₹${estimate.toLocaleString('en-IN')} - ₹${(estimate * 1.3).toLocaleString('en-IN')}
                </span>
                <br>
                <small style="color: #7f8c8d;">Based on current selection</small>
            `;
            estimateDisplay.style.display = 'block';
        } else {
            estimateDisplay.style.display = 'none';
        }
    }
    
    function calculateEstimate() {
        const formData = new FormData(form);
        let estimate = 30000; // Base price
        
        // Brand multiplier
        const brandMultipliers = {
            'Apple': 1.8, 'Dell': 1.2, 'HP': 1.1, 
            'Lenovo': 1.0, 'Asus': 1.05, 'Acer': 0.9
        };
        
        const brand = formData.get('brand');
        if (brand && brandMultipliers[brand]) {
            estimate *= brandMultipliers[brand];
        }
        
        // Processor multiplier
        const processorMultipliers = {
            'i3': 0.8, 'i5': 1.0, 'i7': 1.4, 'i9': 2.0,
            'Ryzen5': 1.0, 'Ryzen7': 1.3
        };
        
        const processor = formData.get('processor');
        if (processor && processorMultipliers[processor]) {
            estimate *= processorMultipliers[processor];
        }
        
        // RAM impact
        const ram = parseInt(formData.get('ram_gb')) || 8;
        estimate *= (ram / 8) * 1.2;
        
        // Storage impact
        const storage = parseInt(formData.get('storage_gb')) || 512;
        estimate *= (storage / 512) * 1.1;
        
        return Math.round(estimate / 1000) * 1000;
    }
}

// Utility function to format numbers
function formatNumber(num) {
    return new Intl.NumberFormat('en-IN').format(num);
}

// Export functions for potential use in console
window.LaptopPricePredictor = {
    initApp,
    validateForm,
    animateResult
};