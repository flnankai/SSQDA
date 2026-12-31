function make_precisions(outputFile)
% One fixed Model 3 graph per dimension; reset the stream at each dimension.
matrices = struct();
for p = [100, 200, 400]
    rng(20260725, 'twister');
    edgeUniform = rand(p,p);
    weight = unifrnd(-1,0,p,p);
    positive = weight > -0.5;
    weight(positive) = weight(positive) + 1;
    raw = (edgeUniform < 0.12) .* weight;
    symmetric = (raw + raw') / 2;
    minEig = min(eig(symmetric,'vector'));
    if p == 100
        % The Python generator applies the final shift from 0.05 to 0.10.
        matrices.omega12 = symmetric + (max(-minEig,0) + 0.05) * eye(p);
    else
        matrices.(sprintf('omega%d',p)) = symmetric + (0.10 - minEig) * eye(p);
    end
end
save(outputFile,'-struct','matrices','-v7');
end
