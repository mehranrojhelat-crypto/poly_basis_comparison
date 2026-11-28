function numerical_stability()
% بررسی عدد شرط ماتریس ون‌درموند برای درجات مختلف

x = linspace(-1, 1, 50)';
degrees = 1:15;
conds = zeros(size(degrees));

for i = 1:length(degrees)
    d = degrees(i);
    V = fliplr(vander(x));
    V = V(:, 1:d+1);
    conds(i) = cond(V);
end

figure('Name', 'Vandermonde Condition Numbers');
semilogy(degrees, conds, 'o-', 'LineWidth', 1.5);
xlabel('Degree');
ylabel('cond(V)');
title('رشد عدد شرط ماتریس ون‌درموند با افزایش درجه');
grid on;

fprintf('Degree | Condition Number\n');
fprintf('------------------------\n');
for i = 1:length(degrees)
    fprintf('%6d | %.4e\n', degrees(i), conds(i));
end
end